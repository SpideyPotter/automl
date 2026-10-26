"""The seam between the scheduler and the executor.

Everything above this protocol - the run state machine, log tailing, the DB,
the leaderboard, the UI - is identical whether a run executes as a Kubernetes
Job or a local subprocess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from automl.core.db import Run, RunState


@dataclass
class Capacity:
    """Why the queue is or isn't movable, so the UI can say more than 'waiting'."""

    free_slots: int
    total_slots: int
    # Set when capacity is consumed by something AutoMl didn't submit, e.g. a
    # stray AgriLab pod_dev.yaml holding the only MIG slice. Without this the
    # scheduler would sit in a submit-fail loop with no explanation.
    foreign_usage: str | None = None

    @property
    def free(self) -> bool:
        return self.free_slots > 0


@dataclass
class StatusReport:
    state: RunState
    error: str | None = None
    # Backend-side diagnostics for pre-start failures, which never reach
    # train.log: image pull errors, OOM kills, admission denials.
    diagnostics: list[str] = field(default_factory=list)


@runtime_checkable
class Backend(Protocol):
    name: str

    def submit(self, run: Run) -> str:
        """Start the run and return an opaque handle (Job name, or PID)."""
        ...

    def status(self, handle: str) -> StatusReport:
        ...

    def cancel(self, handle: str) -> None:
        ...

    def capacity(self) -> Capacity:
        """Read real capacity, not just AutoMl's own bookkeeping."""
        ...

    def cleanup(self, handle: str) -> None:
        """Best-effort release of backend resources. Must not raise."""
        ...


def build_backend(profile=None) -> Backend:
    """Resolve the backend named by the profile. Imported lazily so the k8s
    client isn't required for local dev, and vice versa."""
    from automl.core.config import get_settings

    profile = profile or get_settings().profile()
    if profile.backend == "local":
        from automl.backends.local import LocalBackend

        return LocalBackend(profile)
    if profile.backend == "k8s":
        from automl.backends.k8s import K8sBackend

        return K8sBackend(profile)
    raise ValueError(f"unknown backend: {profile.backend}")
