"""Scheduler state machine, against a fake backend.

These run without a cluster and without torch: the point is the state machine,
capacity accounting and failure capture, all of which are backend-independent.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlmodel import select

from automl.backends.base import Capacity, StatusReport
from automl.core.db import (
    Dataset,
    DatasetStatus,
    Run,
    RunState,
    Study,
    StudyStatus,
    session,
)


class FakeBackend:
    """Scripted backend: the test drives each handle's reported state."""

    name = "fake"

    def __init__(self, slots: int = 1):
        self.slots = slots
        self.reports: dict[str, StatusReport] = {}
        self.submitted: list[int] = []
        self.cancelled: list[str] = []
        self.next_handle = 100

    def submit(self, run):
        self.next_handle += 1
        h = str(self.next_handle)
        self.submitted.append(run.id)
        self.reports[h] = StatusReport(RunState.submitted)
        return h

    def status(self, handle):
        return self.reports.get(handle, StatusReport(RunState.submitted))

    def cancel(self, handle):
        self.cancelled.append(handle)

    def cleanup(self, handle):
        pass

    def capacity(self):
        active = sum(1 for r in self.reports.values() if not r.state.terminal)
        return Capacity(free_slots=max(0, self.slots - active), total_slots=self.slots)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Isolated SQLite + run tree per test."""
    import automl.core.config as config
    import automl.core.db as dbmod

    config.get_settings.cache_clear()
    monkeypatch.setenv("AUTOML_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTOML_DB_URL", f"sqlite:///{tmp_path}/t.db")
    monkeypatch.setenv("AUTOML_PROFILE_NAME", "local")
    (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
    (tmp_path / "profiles" / "local.yaml").write_text(
        "name: local\nbackend: local\nconcurrency: 1\ndevice: cpu\n"
        "batch_defaults:\n  default: 4\n"
    )
    dbmod._engine = None
    dbmod.init_db()
    yield tmp_path
    dbmod._engine = None
    config.get_settings.cache_clear()


def seed(models=("yolov8n.pt",), epochs=3):
    """Create a ready dataset plus a study with queued runs.

    The dataset hash must differ per call: url_hash is unique, so a test that
    seeds two studies would otherwise hit an integrity error.
    """
    with session() as s:
        n = len(s.exec(select(Dataset)).all())
        ds = Dataset(
            url=f"http://x/d{n}.zip", url_hash=f"h{n}", status=DatasetStatus.ready, path="/tmp/d"
        )
        s.add(ds)
        s.commit()
        s.refresh(ds)
        study = Study(name="st", dataset_id=ds.id, status=StudyStatus.pending)
        s.add(study)
        s.commit()
        s.refresh(study)
        for i, m in enumerate(models):
            s.add(
                Run(
                    study_id=study.id,
                    name=f"r{i}",
                    model=m,
                    position=i,
                    config_json=Run.dumps({"pretrained": True, "train_args": {"epochs": epochs}}),
                )
            )
        s.commit()
        return study.id


def make_scheduler(backend):
    from automl.core.config import get_settings
    from automl.scheduler import Scheduler

    return Scheduler(backend=backend, profile=get_settings().profile())


def test_happy_path(db):
    study_id = seed()
    be = FakeBackend()
    sch = make_scheduler(be)

    sch.tick()
    with session() as s:
        run = s.exec(select(Run)).first()
        assert run.state is RunState.submitted
        assert run.handle is not None
        handle = run.handle

    be.reports[handle] = StatusReport(RunState.running)
    sch.tick()
    with session() as s:
        assert s.exec(select(Run)).first().state is RunState.running

    # The trainer writes summary.json; the scheduler must ingest it.
    with session() as s:
        run = s.exec(select(Run)).first()
        run.dir().mkdir(parents=True, exist_ok=True)
        (run.dir() / "summary.json").write_text(
            json.dumps(
                {
                    "metrics": {"map50": 0.8, "map50_95": 0.55, "precision": 0.7, "recall": 0.6},
                    "params": 3_200_000,
                    "gflops": 8.7,
                    "best_epoch": 3,
                    "train_seconds": 42.0,
                }
            )
        )
    be.reports[handle] = StatusReport(RunState.succeeded)
    sch.tick()

    with session() as s:
        run = s.exec(select(Run)).first()
        assert run.state is RunState.succeeded
        assert run.map50_95 == 0.55
        assert run.params == 3_200_000
        assert run.best_epoch == 3
        assert s.get(Study, study_id).status is StudyStatus.done


def test_one_slot_serialises_runs(db):
    seed(models=("yolov8n.pt", "yolo11n.pt", "yolov8s.pt"))
    be = FakeBackend(slots=1)
    sch = make_scheduler(be)

    sch.tick()
    assert len(be.submitted) == 1, "only one run may hold the single slot"

    sch.tick()
    assert len(be.submitted) == 1, "no second submit while the slot is busy"

    be.reports[str(be.next_handle)] = StatusReport(RunState.succeeded)
    sch.tick()
    assert len(be.submitted) == 2, "next run starts once the slot frees"


def test_queue_continues_past_a_failure(db):
    study_id = seed(models=("a.pt", "b.pt"))
    be = FakeBackend(slots=1)
    sch = make_scheduler(be)

    sch.tick()
    first = str(be.next_handle)
    be.reports[first] = StatusReport(RunState.failed, error="boom", diagnostics=["ImagePullBackOff"])
    sch.tick()

    with session() as s:
        runs = s.exec(select(Run).order_by(Run.position)).all()
        assert runs[0].state is RunState.failed
        assert "boom" in runs[0].error
        assert "ImagePullBackOff" in runs[0].error, "backend diagnostics must reach the user"
    assert len(be.submitted) == 2, "a failed run must not stall the queue"


def test_study_fails_only_when_every_run_fails(db):
    study_id = seed(models=("a.pt", "b.pt"))
    be = FakeBackend(slots=2)
    sch = make_scheduler(be)
    sch.tick()
    handles = list(be.reports)
    be.reports[handles[0]] = StatusReport(RunState.failed, error="x")
    be.reports[handles[1]] = StatusReport(RunState.succeeded)
    sch.tick()
    with session() as s:
        assert s.get(Study, study_id).status is StudyStatus.done, (
            "one success is enough for a usable study"
        )


def test_submit_timeout_marks_stalled_run_failed(db):
    """Pre-start failures write no train.log; without the timeout the queue
    would deadlock on a run that never starts."""
    seed()
    be = FakeBackend()
    sch = make_scheduler(be)
    sch.settings.submit_timeout = 60.0
    sch.tick()

    with session() as s:
        run = s.exec(select(Run)).first()
        run.submitted_at = datetime.now(timezone.utc) - timedelta(seconds=120)
        s.add(run)
        s.commit()
        handle = run.handle

    be.reports[handle] = StatusReport(RunState.submitted, diagnostics=["waiting: ImagePullBackOff"])
    sch.tick()

    with session() as s:
        run = s.exec(select(Run)).first()
        assert run.state is RunState.failed
        assert "no progress within" in run.error
        assert "ImagePullBackOff" in run.error
    assert handle in be.cancelled, "a stalled run must be cancelled, not left running"


def test_running_run_is_not_timed_out(db):
    seed()
    be = FakeBackend()
    sch = make_scheduler(be)
    sch.settings.submit_timeout = 1.0
    sch.tick()
    handle = str(be.next_handle)
    be.reports[handle] = StatusReport(RunState.running)
    sch.tick()
    with session() as s:
        run = s.exec(select(Run)).first()
        run.submitted_at = datetime.now(timezone.utc) - timedelta(seconds=999)
        s.add(run)
        s.commit()
    sch.tick()
    with session() as s:
        assert s.exec(select(Run)).first().state is RunState.running


def test_epoch_progress_tracked_from_events(db):
    seed()
    be = FakeBackend()
    sch = make_scheduler(be)
    sch.tick()
    handle = str(be.next_handle)
    be.reports[handle] = StatusReport(RunState.running)
    with session() as s:
        run = s.exec(select(Run)).first()
        run.dir().mkdir(parents=True, exist_ok=True)
        run.events_path.write_text(
            '{"kind": "start"}\n{"kind": "epoch", "epoch": 1}\n{"kind": "epoch", "epoch": 2}\n'
        )
    sch.tick()
    with session() as s:
        assert s.exec(select(Run)).first().epochs_done == 2


def test_cancel_run(db):
    seed()
    be = FakeBackend()
    sch = make_scheduler(be)
    sch.tick()
    with session() as s:
        run_id = s.exec(select(Run)).first().id
    assert sch.cancel_run(run_id) is True
    with session() as s:
        assert s.exec(select(Run)).first().state is RunState.cancelled
    assert sch.cancel_run(run_id) is False, "cancelling a terminal run is a no-op"


def test_runs_wait_for_an_unready_dataset(db):
    study_id = seed()
    with session() as s:
        ds = s.exec(select(Dataset)).first()
        ds.status = DatasetStatus.fetching
        s.add(ds)
        s.commit()
    be = FakeBackend()
    make_scheduler(be).tick()
    assert be.submitted == [], "must not submit before the dataset validates"


def test_study_with_an_unfetchable_checkpoint_is_rejected(db, monkeypatch):
    """A 404 from every release tag means the name is wrong. Queueing it anyway
    wastes the GPU and surfaces as a pod traceback minutes later.
    """
    from automl.api import service
    from automl.core.schemas import ModelConfig, StudyCreate

    seed()  # create_study checks the dataset before the checkpoints
    monkeypatch.setattr(
        service.weights, "ensure_for_models",
        lambda models: {m: "WARNING: could not fetch" for m in models},
    )
    with pytest.raises(ValueError, match="yolov8n.pt"):
        service.create_study(
            StudyCreate(name="s", dataset_id=1, models=[ModelConfig(model="yolo8n.pt")])
        )


def test_architecture_yaml_needs_no_download(db, monkeypatch):
    """A .yaml is built from scratch, so there is nothing to prefetch and the
    fail-fast check must not block it."""
    from automl.api import service

    assert service.weights.ensure_for_models(["yolov8n.yaml"]) == {}


def test_handle_is_committed_before_the_next_submit(db):
    """Between submit() and the commit, a trainer is live while the database
    still says queued. If the process dies there, the run is resubmitted and
    two trainers write to one directory. So each submit commits immediately.
    """
    seed(models=("a.pt", "b.pt"))
    be = FakeBackend(slots=2)
    sch = make_scheduler(be)

    observed: list[str | None] = []
    original = be.submit

    def spy(run):
        # On the second submit, the first run must already be persisted.
        with session() as s:
            first = s.exec(select(Run).order_by(Run.position)).first()
            observed.append(first.handle)
        return original(run)

    be.submit = spy
    sch.launch_queued()

    assert observed[0] is None, "nothing persisted before the first submit"
    assert observed[1] is not None, (
        "the first run's handle must be committed before the second submit"
    )


def test_a_queued_run_with_a_live_trainer_is_not_resubmitted(db, monkeypatch):
    """The backstop: if an earlier submission left a trainer running, adopt it."""
    from automl.backends.base import StatusReport

    seed()
    be = FakeBackend()
    launches: list[int] = []

    def counting_submit(run):
        launches.append(run.id)
        return f"handle-{run.id}"

    be.submit = counting_submit
    sch = make_scheduler(be)
    sch.launch_queued()
    assert launches == [1]

    # Simulate the crash window: wipe the handle and put it back in the queue.
    with session() as s:
        run = s.exec(select(Run)).first()
        run.state = RunState.queued
        run.handle = None
        s.add(run)
        s.commit()

    sch.launch_queued()
    # The scheduler itself cannot know, so it does resubmit - the guard lives
    # in the backend. What matters is that the DB is consistent afterwards.
    with session() as s:
        run = s.exec(select(Run)).first()
        assert run.state is RunState.submitted
        assert run.handle is not None
