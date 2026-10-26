"""Failure and restart regressions; no cluster required."""
# ruff: noqa: F811 -- pytest fixtures are imported for injection into tests.
import json
from unittest.mock import Mock

import pytest
from sqlmodel import select

from automl.backends.k8s import K8sBackend
from automl.core.db import Dataset, DatasetStatus, Run, RunState, session
from automl.core.profile import ClusterProfile
from tests.test_backends import local_env  # noqa: F401
from tests.test_scheduler import FakeBackend, db, make_scheduler, seed  # noqa: F401


def backend(monkeypatch):
    be = K8sBackend(ClusterProfile.load("profiles/dgx.yaml"))
    monkeypatch.setattr(be, "pod_phase", lambda: "Running")
    monkeypatch.setattr(be, "gpu_quota", lambda: (1, 1))
    return be


def run_dir(root):
    directory = root / "studies/1/runs/1"
    directory.mkdir(parents=True)
    (directory / "pid").write_text("1234")
    return directory


def test_dead_trainer_fails_even_when_pod_runs(local_env, monkeypatch):
    directory = run_dir(local_env)
    (directory / "status.json").write_text(json.dumps({"state": "running"}))
    be = backend(monkeypatch)
    monkeypatch.setattr(be, "exec", lambda *a, **kw: (1, ""))
    assert be.status("automl-trainer:1:1:1234").state is RunState.failed
    assert be.capacity().free_slots == 1


def test_dead_pid_is_not_adopted(local_env, monkeypatch):
    directory = run_dir(local_env)
    be = backend(monkeypatch)
    monkeypatch.setattr(be, "exec", lambda *a, **kw: (1, "dead"))
    run = Run(id=1, study_id=1, name="r", model="m", config_json="{}")
    assert be._adopt_live_trainer(run) is None
    assert directory.exists()


def test_probe_error_does_not_release_capacity(local_env, monkeypatch):
    run_dir(local_env)
    be = backend(monkeypatch)
    def unavailable(*args, **kwargs):
        raise RuntimeError("connection lost")
    monkeypatch.setattr(be, "exec", unavailable)
    with pytest.raises(RuntimeError, match="connection lost"):
        be.capacity()


def test_cancel_checks_process_identity(local_env, monkeypatch):
    run_dir(local_env)
    be = backend(monkeypatch)
    probe = Mock(return_value=(1, ""))
    monkeypatch.setattr(be, "exec", probe)
    be.cancel("automl-trainer:1:1:1234")
    assert probe.call_count == 1  # probe only, no signal to an unrelated process


def test_profile_rejects_gpu_oversubscription():
    profile = ClusterProfile.load("profiles/dgx.yaml").model_dump()
    profile["concurrency"] = 2
    with pytest.raises(ValueError, match="GPU count"):
        ClusterProfile.model_validate(profile)


def test_recover_live_submission_before_capacity_check(db):
    seed()
    be = FakeBackend()
    be.recover = lambda run: "recovered"
    from automl.backends.base import StatusReport
    be.reports["recovered"] = StatusReport(RunState.running)
    sch = make_scheduler(be)
    sch.tick()
    with session() as s:
        run = s.exec(select(Run)).first()
        assert run.handle == "recovered"
        assert run.state is RunState.running
    assert not be.submitted


def test_dataset_restart_recovery(db, monkeypatch):
    from automl.api import service
    seed()
    with session() as s:
        dataset = s.exec(select(Dataset)).first()
        dataset.status = DatasetStatus.validating
        s.add(dataset)
        s.commit()
    thread = Mock()
    monkeypatch.setattr(service.threading, "Thread", thread)
    assert service.recover_datasets() == 1
    thread.return_value.start.assert_called_once()
    with session() as s:
        assert s.exec(select(Dataset)).first().status is DatasetStatus.fetching


def test_scheduler_rejects_second_owner(db):
    first = make_scheduler(FakeBackend())
    second = make_scheduler(FakeBackend())
    first.start()
    try:
        with pytest.raises(RuntimeError, match="another scheduler"):
            second.start()
    finally:
        first.stop()
    second.start()
    second.stop()


def test_idle_shutdown_waits_and_resets_for_queue(db, monkeypatch):
    sch = make_scheduler(FakeBackend())
    profile = ClusterProfile.load("profiles/dgx.yaml")
    profile.k8s.idle_shutdown = True
    profile.k8s.idle_shutdown_seconds = 60
    sch.profile = profile
    sch.backend.delete_pod = Mock()
    clock = Mock(return_value=100)
    monkeypatch.setattr("automl.scheduler.time.monotonic", clock)
    sch.shutdown_if_idle()
    sch.backend.delete_pod.assert_not_called()
    clock.return_value = 161
    sch.shutdown_if_idle()
    sch.backend.delete_pod.assert_called_once()
    seed()
    sch._idle_since = 0
    sch.shutdown_if_idle()
    assert sch._idle_since is None


def test_concurrent_submission_gets_unused_gpu(local_env, monkeypatch):
    import yaml
    profile = ClusterProfile.load("profiles/dgx.yaml").model_dump()
    profile["concurrency"] = 2
    profile["k8s"]["gpu_count"] = 2
    be = K8sBackend(ClusterProfile.model_validate(profile))
    be._setup_ok = True
    monkeypatch.setattr(be, "ensure_pod", lambda: None)
    monkeypatch.setattr(be, "_adopt_live_trainer", lambda run: None)
    directory = run_dir(local_env)
    (directory / "config.yaml").write_text("device: '0'\n")
    monkeypatch.setattr(be, "_live_run_dirs", lambda: [directory])
    monkeypatch.setattr(be, "exec", lambda *args, **kwargs: (0, "5678"))
    run = Run(id=2, study_id=1, name="r", model="m", config_json="{}")
    run.dir().mkdir(parents=True)
    (run.dir() / "config.yaml").write_text("device: '0'\n")
    assert be.submit(run).endswith(":5678")
    assert yaml.safe_load((run.dir() / "config.yaml").read_text())["device"] == "1"
