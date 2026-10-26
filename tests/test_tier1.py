"""Failure diagnosis, cost-normalised metrics, artifact safety, self-healing."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from automl.core.db import Run, RunState, Study, StudyStatus, session
from automl.core.failures import classify, summarise
from tests.test_scheduler import FakeBackend, db, make_scheduler, seed  # noqa: F401


class TestFailureDiagnosis:
    def test_oom_reads_batch_and_suggests_halving(self):
        d = classify("RuntimeError: CUDA out of memory. batch=16 imgsz=640")
        assert d.kind == "oom"
        assert "batch 8" in d.hint

    def test_oom_without_a_batch_size_still_advises(self):
        d = classify("torch.OutOfMemoryError: CUDA out of memory")
        assert d.kind == "oom"
        assert d.hint

    @pytest.mark.parametrize(
        "text,kind",
        [
            ("[Errno 2] No such file or directory: 'yolo8n.pt'", "missing_weights"),
            ("Dataset '/w/x.yaml' images not found, missing path '/home/u/images/val'", "dataset_path"),
            ("DataLoader worker (pid 9) is killed by signal: Bus error", "shm"),
            ("no progress within 900s of submission", "never_started"),
            ("trainer pod left Running (phase=Failed) mid-run", "pod_died"),
            ("cancelled by operator", "cancelled"),
        ],
    )
    def test_known_failures_are_classified(self, text, kind):
        assert classify(text).kind == kind

    def test_unknown_failure_is_not_invented(self):
        assert classify("a wholly novel explosion") is None
        # ... but the summary still gives the card something real to show.
        assert summarise("a wholly novel explosion") == "a wholly novel explosion"

    def test_summary_skips_traceback_scaffolding(self):
        raw = 'Traceback (most recent call last):\n  File "x.py", line 1\nValueError: the real problem'
        assert summarise(raw) == "ValueError: the real problem"

    def test_no_error_means_no_diagnosis(self):
        assert classify(None) is None and summarise(None) is None


class TestCostMetrics:
    def test_cost_columns_are_derived(self, db):
        from automl.api.service import leaderboard

        study_id = seed(models=("yolov8n.pt",))
        with session() as s:
            run = s.exec(select(Run)).first()
            run.state = RunState.succeeded
            run.map50_95 = 0.60
            run.gflops = 8.0
            run.params = 3_000_000
            run.train_seconds = 120.0
            run.best_epoch = 8
            run.epochs_done = 10
            s.add(run)
            s.commit()

        row = leaderboard(study_id)[0]
        assert row.map_per_gflop == 0.075
        assert row.map_per_mparam == 0.2
        assert row.minutes == 2.0
        assert row.epochs_past_best == 2

    def test_missing_inputs_leave_cost_columns_empty(self, db):
        """A queued run has no metrics; the columns must be None, not zero,
        so the UI shows a dash instead of claiming 0 efficiency."""
        from automl.api.service import leaderboard

        study_id = seed()
        row = leaderboard(study_id)[0]
        assert row.map_per_gflop is None
        assert row.minutes is None

    def test_unfinished_runs_sort_last(self, db):
        from automl.api.service import leaderboard

        study_id = seed(models=("a.pt", "b.pt"))
        with session() as s:
            runs = s.exec(select(Run).order_by(Run.position)).all()
            runs[1].state = RunState.succeeded
            runs[1].map50_95 = 0.4
            s.add(runs[1])
            s.commit()
        rows = leaderboard(study_id)
        assert rows[0].map50_95 == 0.4
        assert rows[1].map50_95 is None


class TestSelfHealing:
    def test_rollup_corrects_a_stale_terminal_status(self, db):
        """A study marked failed must be corrected once a run reads succeeded.
        Rollup used to skip terminal studies, so the error was permanent.
        """
        study_id = seed()
        be = FakeBackend()
        sch = make_scheduler(be)
        with session() as s:
            study = s.get(Study, study_id)
            study.status = StudyStatus.failed
            run = s.exec(select(Run)).first()
            run.state = RunState.succeeded
            s.add(study)
            s.add(run)
            s.commit()

        sch.rollup_studies()
        with session() as s:
            assert s.get(Study, study_id).status is StudyStatus.done

    def test_poll_does_not_overwrite_a_cancellation(self, db):
        """The scheduler and an API cancel run in different threads. Polling
        used to clobber the cancel and report the run as succeeded.
        """
        from automl.backends.base import StatusReport

        seed()
        be = FakeBackend()
        sch = make_scheduler(be)
        sch.tick()
        with session() as s:
            run_id = s.exec(select(Run)).first().id
        handle = str(be.next_handle)

        sch.cancel_run(run_id)
        # The backend still believes the run finished fine.
        be.reports[handle] = StatusReport(RunState.succeeded)
        sch.poll_active()

        with session() as s:
            assert s.exec(select(Run)).first().state is RunState.cancelled


class TestQueuePosition:
    def test_positions_are_zero_based_and_ordered(self, db):
        seed(models=("a.pt", "b.pt", "c.pt"))
        be = FakeBackend(slots=1)
        sch = make_scheduler(be)
        sch.tick()  # first run leaves the queue
        positions = sch.queue_positions()
        assert sorted(positions.values()) == [0, 1]


class TestArtifactSafety:
    @pytest.mark.parametrize(
        "bad", ["../../../../etc/passwd", "/etc/passwd", "ultralytics/../../../automl.db", "../"]
    )
    def test_paths_cannot_escape_the_run_directory(self, db, bad):
        """Artifact paths arrive from URLs, so traversal must be refused
        before anything touches the filesystem."""
        from fastapi import HTTPException

        from automl.api.app import _safe_run_file

        seed()
        with session() as s:
            run = s.exec(select(Run)).first()
            run.dir().mkdir(parents=True, exist_ok=True)
            run_id = run.id
        with pytest.raises(HTTPException) as exc:
            _safe_run_file(run_id, bad)
        assert exc.value.status_code in (400, 404)

    def test_a_real_artifact_inside_the_run_dir_resolves(self, db):
        from automl.api.app import _safe_run_file

        seed()
        with session() as s:
            run = s.exec(select(Run)).first()
            d = run.dir() / "ultralytics" / "val"
            d.mkdir(parents=True, exist_ok=True)
            (d / "confusion_matrix.png").write_bytes(b"\x89PNG")
            run_id = run.id
        got = _safe_run_file(run_id, "ultralytics/val/confusion_matrix.png")
        assert got.name == "confusion_matrix.png"


class TestArtifactListing:
    def test_listing_is_ordered_and_deduplicated(self, db):
        from automl.api.service import list_artifacts

        seed()
        with session() as s:
            run = s.exec(select(Run)).first()
            for sub in ("ultralytics/val", f"ultralytics/{run.name}"):
                d = run.dir() / sub
                d.mkdir(parents=True, exist_ok=True)
                for f in ("confusion_matrix.png", "BoxPR_curve.png"):
                    (d / f).write_bytes(b"x")
            arts = list_artifacts(run)
        names = [a["path"].rsplit("/", 1)[1] for a in arts]
        assert names == ["confusion_matrix.png", "BoxPR_curve.png"], "val/ wins, no duplicates"
        assert all(a["label"] for a in arts)
