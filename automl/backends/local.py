"""Run training as a subprocess on this host.

This is the dev loop - CPU-only smoke tests on a tiny dataset, so the trainer,
API and UI can be iterated on without queueing behind the cluster's single MIG
slice. It is also the fallback if we ever want to drive a GPU box directly.
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
from pathlib import Path

from automl.backends.base import Capacity, StatusReport
from automl.core.config import get_settings
from automl.core.db import Run, RunState
from automl.core.profile import ClusterProfile


def _alive(pid: int) -> bool:
    """True only if the process exists AND is not a zombie.

    os.kill(pid, 0) succeeds for a zombie, so a finished trainer whose exit
    status nobody has reaped would look alive forever and deadlock the queue.
    """
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminal_status(run_dir: Path) -> str | None:
    """Terminal state recorded by the trainer, if any."""
    f = run_dir / "status.json"
    if not f.exists():
        return None
    try:
        state = json.loads(f.read_text()).get("state")
    except (json.JSONDecodeError, OSError):
        return None
    return state if state in ("succeeded", "failed") else None


class LocalBackend:
    name = "local"

    def __init__(self, profile: ClusterProfile):
        self.profile = profile
        self.settings = get_settings()
        # Keep Popen handles so finished children get reaped instead of piling
        # up as zombies for the lifetime of the API process.
        self._procs: dict[int, subprocess.Popen] = {}

    def _reap(self) -> None:
        for pid, proc in list(self._procs.items()):
            if proc.poll() is not None:
                self._procs.pop(pid, None)

    def _python(self) -> str:
        return os.environ.get("AUTOML_TRAINER_PYTHON", sys.executable)

    def _script(self) -> Path:
        """AUTOML_TRAINER=stub swaps in the torch-free stub, so the control plane
        can be exercised on the login host. The real trainer runs in the pod."""
        name = "stub_train.py" if os.environ.get("AUTOML_TRAINER") == "stub" else "train.py"
        return self.settings.root / "trainer" / name

    def recover(self, run: Run) -> str | None:
        try:
            pid = int((run.dir() / "pid").read_text().strip())
            if _terminal_status(run.dir()) is not None:
                return str(pid)
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(bytes([0]))
            if _alive(pid) and str(run.dir()).encode() in cmdline:
                return str(pid)
        except (ValueError, OSError):
            pass
        return None

    def submit(self, run: Run) -> str:
        run_dir = run.dir()
        run_dir.mkdir(parents=True, exist_ok=True)
        pid_file = run_dir / "pid"
        if pid_file.exists() and _terminal_status(run_dir) is None:
            try:
                pid = int(pid_file.read_text().strip())
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(bytes([0]))
                if _alive(pid) and str(run_dir).encode() in cmdline:
                    return str(pid)
            except (ValueError, OSError):
                pass
        log = run.log_path.open("ab", buffering=0)
        # start_new_session detaches the trainer from the API process, so a
        # uvicorn reload or restart doesn't take running trainings with it.
        proc = subprocess.Popen(
            [self._python(), str(self._script()), str(run_dir)],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=str(self.settings.root),
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        log.close()
        (run_dir / "pid").write_text(str(proc.pid))
        self._procs[proc.pid] = proc
        return str(proc.pid)

    def status(self, handle: str) -> StatusReport:
        self._reap()
        pid = int(handle)
        run_dir = self._dir_for_pid(pid)
        status_file = (run_dir / "status.json") if run_dir else None

        # status.json is the authoritative terminal marker: it distinguishes a
        # trainer that failed cleanly from one that was killed out from under us.
        if status_file and status_file.exists():
            try:
                data = json.loads(status_file.read_text())
            except json.JSONDecodeError:
                data = {}
            state = data.get("state")
            if state == "succeeded":
                return StatusReport(RunState.succeeded)
            if state == "failed":
                return StatusReport(RunState.failed, error=data.get("error", "trainer failed"))

        if _alive(pid):
            return StatusReport(RunState.running)

        # Process gone with no terminal marker: killed by the OOM killer or a
        # stray signal. Surface the tail of the log so the UI isn't blank.
        diagnostics = []
        if run_dir and (run_dir / "train.log").exists():
            tail = (run_dir / "train.log").read_text(errors="replace").splitlines()[-20:]
            diagnostics = tail
        return StatusReport(
            RunState.failed,
            error="trainer exited without writing status.json (killed, or crashed hard)",
            diagnostics=diagnostics,
        )

    def cancel(self, handle: str) -> None:
        pid = int(handle)
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    def cleanup(self, handle: str) -> None:
        return None

    def capacity(self) -> Capacity:
        """Count occupied slots from pid files, so capacity survives an API
        restart instead of resetting to 'all free'.

        A run whose trainer recorded a terminal status is done regardless of
        what its process table entry looks like; liveness is only consulted
        for runs with no terminal marker.
        """
        self._reap()
        running = 0
        for pid_file in self.settings.studies_dir.glob("*/runs/*/pid"):
            if _terminal_status(pid_file.parent) is not None:
                continue
            try:
                if _alive(int(pid_file.read_text().strip())):
                    running += 1
            except (ValueError, OSError):
                continue
        total = self.profile.concurrency
        return Capacity(free_slots=max(0, total - running), total_slots=total)

    def _dir_for_pid(self, pid: int) -> Path | None:
        for pid_file in self.settings.studies_dir.glob("*/runs/*/pid"):
            try:
                if int(pid_file.read_text().strip()) == pid:
                    return pid_file.parent
            except (ValueError, OSError):
                continue
        return None
