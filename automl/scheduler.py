"""The queue. Moves runs through the state machine and is the only writer of
Run.state.

Backend-agnostic by construction: it talks to the Backend protocol and never
mentions Kubernetes, pods or processes. Concurrency comes from the profile -
1 on the DGX because there is one MIG slice, higher in-house.
"""

from __future__ import annotations

import fcntl
import json
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlmodel import select

from automl.backends.base import Backend, build_backend
from automl.core.config import get_settings
from automl.core.db import Dataset, DatasetStatus, Run, RunState, Study, StudyStatus, session
from automl.core.failures import classify
from automl.training.catalog import model_family

log = logging.getLogger("automl.scheduler")


def _utc(dt: datetime | None) -> datetime | None:
    """SQLite round-trips datetimes without tzinfo; re-attach UTC before math."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def count_epochs(events_path: Path) -> int:
    if not events_path.exists():
        return 0
    n = 0
    try:
        with events_path.open() as fh:
            for line in fh:
                if '"kind": "epoch"' in line or '"kind":"epoch"' in line:
                    n += 1
    except OSError:
        return 0
    return n


def prepare_run_dir(run: Run, dataset: Dataset, profile) -> Path:
    """Write the config.yaml the trainer consumes.

    Paths are written as the *trainer* will see them: a pod sees the mount
    path, a subprocess sees the host path. Nothing above the backend needs to
    know which, so the translation happens here, once.
    """
    settings = get_settings()
    run_dir = run.dir()
    run_dir.mkdir(parents=True, exist_ok=True)

    def as_seen(p: Path) -> str:
        if profile.backend == "k8s" and profile.k8s:
            root = Path(settings.root).resolve()
            try:
                rel = Path(p).resolve().relative_to(root)
            except ValueError:
                return str(p)
            return str(Path(profile.k8s.mount_path) / rel)
        return str(p)

    cfg: dict[str, Any] = {
        "model": run.model,
        "engine": run.config.get("engine", "auto"),
        "family": run.config.get("family", model_family(run.model)),
        "task": run.config.get("task", "object_detection"),
        "name": run.name,
        "pretrained": run.config.get("pretrained", True),
        "data": as_seen(Path(dataset.path) / "data.yaml"),
        "weights_dir": as_seen(settings.weights_dir),
        "device": profile.device,
        "class_names": dataset.class_names,
        "train_args": run.config.get("train_args", {}),
    }
    if run.config.get("adapter"):
        adapter = dict(run.config["adapter"])
        adapter["file"] = as_seen(Path(settings.root) / adapter["path"])
        cfg["adapter"] = adapter
    if run.config.get("smoke"):
        cfg["smoke"] = run.config["smoke"]
    if run.config.get("probe"):
        cfg["probe"] = run.config["probe"]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run_dir


def ingest_summary(run: Run) -> None:
    """Copy summary.json into the leaderboard columns."""
    path = run.summary_path
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return
    metrics = data.get("metrics") or data.get("metrics_final") or {}
    run.map50 = metrics.get("map50")
    run.map50_95 = metrics.get("map50_95")
    run.precision = metrics.get("precision")
    run.recall = metrics.get("recall")
    run.params = data.get("params")
    run.gflops = data.get("gflops")
    run.best_epoch = data.get("best_epoch")
    run.train_seconds = data.get("train_seconds")


def smoke_first(runs: list[Run]) -> list[Run]:
    """Coding-agent smoke tests are minutes long and block a person waiting to
    review code, so they jump the queue (stable: FIFO otherwise)."""
    return sorted(runs, key=lambda r: not (r.config.get("smoke") or r.config.get("probe")))


class Scheduler:
    def __init__(self, backend: Backend | None = None, profile=None):
        self.settings = get_settings()
        self.profile = profile or self.settings.profile()
        self.backend = backend or build_backend(self.profile)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ownership = None
        self._idle_since = None
        self.last_capacity = None
        self.last_error: str | None = None

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        # This deployment uses one scheduler and shared local SQLite/storage.
        # Fail visibly if another API worker already owns scheduling.
        ownership = (self.settings.root / ".scheduler.lock").open("a")
        try:
            fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ownership.close()
            raise RuntimeError("another scheduler owns this workspace; run one API worker")
        self._ownership = ownership
        from automl.api.service import recover_datasets
        recover_datasets()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="automl-scheduler", daemon=True)
        self._thread.start()
        log.info("scheduler started (backend=%s concurrency=%d)", self.backend.name, self.profile.concurrency)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        if self._ownership and (not self._thread or not self._thread.is_alive()):
            self._ownership.close()
            self._ownership = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
                self.last_error = None
            except Exception as exc:  # a scheduler crash would silently stall every study
                self.last_error = str(exc)
                log.exception("scheduler tick failed")
            self._stop.wait(self.settings.poll_interval)

    # ---- one pass --------------------------------------------------------
    def tick(self) -> None:
        self.recover_submissions()
        self.poll_active()
        self.launch_queued()
        self.rollup_studies()
        self.shutdown_if_idle()

    def recover_submissions(self) -> None:
        recover = getattr(self.backend, "recover", None)
        if recover is None:
            return
        with session() as s:
            for run in s.exec(select(Run).where(Run.state == RunState.queued)).all():
                handle = recover(run)
                if handle:
                    run.handle = handle
                    run.state = RunState.submitted
                    run.submitted_at = datetime.now(UTC)
                    s.add(run)
            s.commit()

    def shutdown_if_idle(self) -> None:
        k = self.profile.k8s
        if self.profile.backend != "k8s" or not k or not k.idle_shutdown:
            return
        with session() as s:
            pending = s.exec(select(Run).where(
                Run.state.in_([RunState.queued, RunState.submitted, RunState.running])
            )).first()
        if pending or self.backend.capacity().free_slots != self.profile.concurrency:
            self._idle_since = None
            return
        now = time.monotonic()
        if self._idle_since is None:
            self._idle_since = now
        if now - self._idle_since >= k.idle_shutdown_seconds:
            self.backend.delete_pod()
            self._idle_since = None

    def poll_active(self) -> None:
        with session() as s:
            active = s.exec(
                select(Run).where(Run.state.in_([RunState.submitted, RunState.running]))
            ).all()
            for run in active:
                if not run.handle:
                    continue
                report = self.backend.status(run.handle)
                # A cancel may have landed from an API thread between the
                # select above and now. Re-read before writing, or we would
                # overwrite it and report a cancelled run as succeeded.
                s.refresh(run)
                if run.state.terminal:
                    continue
                changed = False

                if report.state is RunState.running and run.state is RunState.submitted:
                    run.state = RunState.running
                    run.started_at = datetime.now(UTC)
                    changed = True

                epochs = count_epochs(run.events_path)
                if epochs != run.epochs_done:
                    run.epochs_done = epochs
                    changed = True

                if report.state.terminal:
                    run.state = report.state
                    run.finished_at = datetime.now(UTC)
                    if report.state is RunState.succeeded:
                        ingest_summary(run)
                    else:
                        raw = report.error or "run failed"
                        parts = []
                        diagnosis = classify("\n".join([raw, *report.diagnostics]))
                        if diagnosis:
                            parts.append(diagnosis.render())
                            parts.append("--- raw error ---")
                        parts.append(raw)
                        if report.diagnostics:
                            parts.append("--- backend diagnostics ---")
                            parts.extend(report.diagnostics)
                        run.error = "\n".join(parts)
                    self.backend.cleanup(run.handle)
                    changed = True
                elif self._stalled(run, epochs):
                    # Pre-start failures write no train.log, so without this a
                    # run sits in 'submitted' forever and the queue deadlocks.
                    detail = self.backend.status(run.handle)
                    run.state = RunState.failed
                    run.finished_at = datetime.now(UTC)
                    run.error = "\n".join(
                        [
                            f"no progress within {self.settings.submit_timeout:.0f}s of submission",
                            *(detail.diagnostics or []),
                        ]
                    )
                    self.backend.cancel(run.handle)
                    self.backend.cleanup(run.handle)
                    changed = True

                if changed:
                    s.add(run)
            s.commit()

    def _stalled(self, run: Run, epochs: int) -> bool:
        if epochs > 0 or run.state is RunState.running:
            return False
        submitted = _utc(run.submitted_at)
        if not submitted:
            return False
        deadline = submitted + timedelta(seconds=self.settings.submit_timeout)
        return datetime.now(UTC) > deadline

    def launch_queued(self) -> None:
        capacity = self.backend.capacity()
        self.last_capacity = capacity
        if not capacity.free:
            return

        with session() as s:
            # FIFO by study, then by the order models were submitted.
            queued = s.exec(
                select(Run)
                .where(Run.state == RunState.queued)
                .order_by(Run.study_id, Run.position, Run.id)
            ).all()
            queued = smoke_first(queued)
            slots = capacity.free_slots
            for run in queued:
                if slots <= 0:
                    break
                study = s.get(Study, run.study_id)
                dataset = s.get(Dataset, study.dataset_id) if study else None
                if not dataset or dataset.status is not DatasetStatus.ready:
                    continue
                try:
                    prepare_run_dir(run, dataset, self.profile)
                    run.handle = self.backend.submit(run)
                    run.state = RunState.submitted
                    run.submitted_at = datetime.now(UTC)
                    slots -= 1
                except Exception as exc:
                    log.exception("submit failed for run %s", run.id)
                    run.state = RunState.failed
                    run.error = f"submit failed: {exc}"
                    run.finished_at = datetime.now(UTC)
                # Commit per run, not after the loop. Between submit() and the
                # commit a trainer is already live while the database still
                # says queued; if this process dies in that window the run is
                # resubmitted and two trainers write to one directory.
                s.add(run)
                s.commit()

    def rollup_studies(self) -> None:
        """Recompute every study's status from its runs.

        Deliberately not restricted to pending/running studies: a status that
        went wrong once - say a run flipped state after the study was already
        marked failed - would otherwise stay wrong forever. Recomputing is
        cheap and self-healing.
        """
        with session() as s:
            for study in s.exec(select(Study)).all():
                runs = s.exec(select(Run).where(Run.study_id == study.id)).all()
                if not runs:
                    continue
                states = [r.state for r in runs]
                if all(st.terminal for st in states):
                    ok = any(st is RunState.succeeded for st in states)
                    want = StudyStatus.done if ok else StudyStatus.failed
                elif any(st in (RunState.running, RunState.submitted) for st in states):
                    want = StudyStatus.running
                else:
                    want = StudyStatus.pending
                if study.status is not want:
                    study.status = want
                    s.add(study)
            s.commit()

    def queue_positions(self) -> dict[int, int]:
        """run_id -> 0-based position in the global queue.

        With one GPU slice, "why hasn't my run started" is the most common
        question; position answers it without opening the run.
        """
        with session() as s:
            queued = s.exec(
                select(Run)
                .where(Run.state == RunState.queued)
                .order_by(Run.study_id, Run.position, Run.id)
            ).all()
        return {r.id: i for i, r in enumerate(smoke_first(queued))}

    # ---- operator actions ------------------------------------------------
    def cancel_run(self, run_id: int) -> bool:
        with session() as s:
            run = s.get(Run, run_id)
            if not run or run.state.terminal:
                return False
            if run.handle:
                self.backend.cancel(run.handle)
                self.backend.cleanup(run.handle)
            run.state = RunState.cancelled
            run.finished_at = datetime.now(UTC)
            run.error = "cancelled by operator"
            s.add(run)
            s.commit()
            return True

    def cancel_study(self, study_id: int) -> int:
        with session() as s:
            ids = [
                r.id
                for r in s.exec(select(Run).where(Run.study_id == study_id)).all()
                if not r.state.terminal
            ]
        return sum(1 for rid in ids if self.cancel_run(rid))
