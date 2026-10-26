from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from automl.core.profile import ClusterProfile


@pytest.fixture
def local_env(tmp_path, monkeypatch):
    import automl.core.config as config
    import automl.core.db as dbmod

    config.get_settings.cache_clear()
    monkeypatch.setenv("AUTOML_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTOML_DB_URL", f"sqlite:///{tmp_path}/t.db")
    (tmp_path / "studies").mkdir(parents=True, exist_ok=True)
    dbmod._engine = None
    yield tmp_path
    dbmod._engine = None
    config.get_settings.cache_clear()


def _profile():
    return ClusterProfile.model_validate(
        {"name": "local", "backend": "local", "concurrency": 1, "device": "cpu"}
    )


def test_zombie_child_does_not_hold_a_slot(local_env):
    """Regression: a finished trainer stays in the process table as a zombie
    until reaped, and os.kill(pid, 0) succeeds on zombies. Reading liveness
    alone kept capacity at 0 forever and deadlocked the queue after one run.
    """
    from automl.backends.local import LocalBackend

    be = LocalBackend(_profile())
    run_dir = local_env / "studies" / "1" / "runs" / "1"
    run_dir.mkdir(parents=True)

    # A real zombie: exits immediately, deliberately not waited on.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    time.sleep(0.5)
    (run_dir / "pid").write_text(str(proc.pid))

    state = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    assert state == "Z", "precondition: the child should be an unreaped zombie"
    os.kill(proc.pid, 0)  # succeeds despite being dead - the trap

    assert be.capacity().free_slots == 1, "a zombie must not occupy a slot"
    proc.wait()


def test_terminal_status_frees_the_slot(local_env):
    """Capacity trusts the trainer's own terminal marker over the process table."""
    from automl.backends.local import LocalBackend

    be = LocalBackend(_profile())
    run_dir = local_env / "studies" / "1" / "runs" / "2"
    run_dir.mkdir(parents=True)
    (run_dir / "pid").write_text(str(os.getpid()))  # very much alive
    assert be.capacity().free_slots == 0

    (run_dir / "status.json").write_text(json.dumps({"state": "succeeded"}))
    assert be.capacity().free_slots == 1


def test_live_run_occupies_the_slot(local_env):
    from automl.backends.local import LocalBackend

    be = LocalBackend(_profile())
    run_dir = local_env / "studies" / "1" / "runs" / "3"
    run_dir.mkdir(parents=True)
    (run_dir / "pid").write_text(str(os.getpid()))
    (run_dir / "status.json").write_text(json.dumps({"state": "running"}))
    assert be.capacity().free_slots == 0


def test_missing_status_after_death_is_a_failure(local_env):
    """A trainer killed by the OOM killer writes no terminal marker; the run
    must fail with the log tail rather than hang."""
    from automl.backends.local import LocalBackend

    be = LocalBackend(_profile())
    run_dir = local_env / "studies" / "1" / "runs" / "4"
    run_dir.mkdir(parents=True)
    (run_dir / "pid").write_text("999999")
    (run_dir / "train.log").write_text("epoch 1\nepoch 2\nKilled\n")
    report = be.status("999999")
    assert report.state.value == "failed"
    assert "without writing status.json" in report.error
    assert "Killed" in report.diagnostics


def test_k8s_profile_translates_host_paths_to_mount_paths():
    """A pod sees <mount>/studies/..., the host sees <root>/studies/...; getting
    this wrong makes the trainer open a path that does not exist in the pod."""
    from automl.api.service import get_settings
    from automl.core.db import Dataset, Run
    from automl.scheduler import prepare_run_dir

    profile = ClusterProfile.load("profiles/dgx.yaml")
    settings = get_settings()
    run = Run(
        id=7,
        study_id=3,
        name="r",
        model="yolov8n.pt",
        config_json=Run.dumps({"pretrained": True, "train_args": {"epochs": 2}}),
    )
    dataset = Dataset(
        url="u", url_hash="h", path=str(settings.data_dir / "abc"), class_names_json='["a"]'
    )
    import yaml

    cfg_path = prepare_run_dir(run, dataset, profile)
    cfg = yaml.safe_load((cfg_path / "config.yaml").read_text())
    mount = profile.k8s.mount_path
    assert cfg["data"] == f"{mount}/data/abc/data.yaml"
    assert cfg["weights_dir"] == f"{mount}/weights"
    assert cfg["device"] == "0"


def test_local_profile_keeps_host_paths():
    from automl.core.db import Dataset, Run
    from automl.scheduler import prepare_run_dir

    profile = ClusterProfile.load("profiles/local.yaml")
    run = Run(
        id=8,
        study_id=3,
        name="r",
        model="yolov8n.pt",
        config_json=Run.dumps({"pretrained": True, "train_args": {"epochs": 2}}),
    )
    dataset = Dataset(url="u", url_hash="h", path="/data/xyz", class_names_json='["a"]')
    import yaml

    cfg = yaml.safe_load((prepare_run_dir(run, dataset, profile) / "config.yaml").read_text())
    assert cfg["data"] == "/data/xyz/data.yaml"
    assert cfg["device"] == "cpu"


def test_k8s_handle_resolves_the_right_run_dir(local_env, monkeypatch):
    """Regression: run dirs were found by glob('*/runs/<id>'), so a stale
    studies/<other>/runs/<id> left behind by an earlier database could shadow
    the real one and the backend would read the wrong run's status.json.
    """
    import json as _json

    from automl.backends.k8s import K8sBackend

    profile = ClusterProfile.load("profiles/dgx.yaml")
    be = K8sBackend(profile)
    monkeypatch.setattr(be, "pod_phase", lambda: "Running")

    stale = local_env / "studies" / "3" / "runs" / "7"
    real = local_env / "studies" / "4" / "runs" / "7"
    stale.mkdir(parents=True)
    real.mkdir(parents=True)
    stale.joinpath("status.json").write_text(_json.dumps({"state": "failed", "error": "stale"}))
    real.joinpath("status.json").write_text(_json.dumps({"state": "succeeded"}))

    # study 4, run 7 - must read the real one even though study 3 sorts first.
    report = be.status(f"{profile.k8s.pod_name}:4:7:1234")
    assert report.state.value == "succeeded", "resolved the stale directory instead of the real one"

    assert be._run_dir(3, 7) == stale
    assert be._run_dir(4, 7) == real


def test_k8s_legacy_handle_still_parses(local_env):
    from automl.backends.k8s import K8sBackend

    profile = ClusterProfile.load("profiles/dgx.yaml")
    be = K8sBackend(profile)
    pod, study_id, run_id, pid = be._parse("automl-trainer:7:1234")
    assert (study_id, run_id, pid) == (None, 7, 1234)
    pod, study_id, run_id, pid = be._parse("automl-trainer:4:7:1234")
    assert (study_id, run_id, pid) == (4, 7, 1234)
