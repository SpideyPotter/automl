"""SQLModel tables. The AutoMl database is the source of truth; MLflow is for
continuity with AgriLab and for v2 to query."""

from __future__ import annotations

import enum
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Column, Text
from sqlmodel import Field, Session, SQLModel, create_engine, select

from automl.core.config import get_settings


def utcnow() -> datetime:
    return datetime.now(UTC)


class DatasetStatus(str, enum.Enum):
    pending = "pending"
    fetching = "fetching"
    validating = "validating"
    ready = "ready"
    failed = "failed"


class RunState(str, enum.Enum):
    """The one run state machine, identical for every backend."""

    queued = "queued"
    submitted = "submitted"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (RunState.succeeded, RunState.failed, RunState.cancelled)


class StudyStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"


class JSONMixin:
    """SQLite has no JSON column we need; store text and convert at the edges."""

    @staticmethod
    def dumps(value: Any) -> str:
        return json.dumps(value, default=str)

    @staticmethod
    def loads(value: str | None) -> Any:
        return json.loads(value) if value else None


class Dataset(SQLModel, JSONMixin, table=True):
    id: int | None = Field(default=None, primary_key=True)
    url: str
    source: str = "http"
    url_hash: str = Field(index=True, unique=True)
    path: str | None = None
    status: DatasetStatus = DatasetStatus.pending
    error: str | None = Field(default=None, sa_column=Column(Text))
    n_classes: int | None = None
    class_names_json: str | None = Field(default=None, sa_column=Column(Text))
    stats_json: str | None = Field(default=None, sa_column=Column(Text))
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def class_names(self) -> list[str]:
        return self.loads(self.class_names_json) or []

    @property
    def stats(self) -> dict[str, Any]:
        return self.loads(self.stats_json) or {}


class Study(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    dataset_id: int = Field(foreign_key="dataset.id", index=True)
    status: StudyStatus = StudyStatus.pending
    created_at: datetime = Field(default_factory=utcnow)


class Run(SQLModel, JSONMixin, table=True):
    id: int | None = Field(default=None, primary_key=True)
    study_id: int = Field(foreign_key="study.id", index=True)
    name: str
    model: str
    position: int = 0
    state: RunState = Field(default=RunState.queued, index=True)
    config_json: str = Field(sa_column=Column(Text))
    # Backend handle: a k8s Job name, or a local PID. Opaque above the backend.
    handle: str | None = None
    error: str | None = Field(default=None, sa_column=Column(Text))
    created_at: datetime = Field(default_factory=utcnow)
    submitted_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    # Leaderboard columns, filled from summary.json on success.
    map50: float | None = None
    map50_95: float | None = None
    precision: float | None = None
    recall: float | None = None
    params: int | None = None
    gflops: float | None = None
    best_epoch: int | None = None
    train_seconds: float | None = None
    epochs_done: int = 0

    @property
    def config(self) -> dict[str, Any]:
        return self.loads(self.config_json) or {}

    def dir(self) -> Path:
        """Runs are addressed by run directory, never by host path, so a PVC
        can replace hostPath without touching anything above the backend."""
        return get_settings().studies_dir / str(self.study_id) / "runs" / str(self.id)

    @property
    def log_path(self) -> Path:
        return self.dir() / "train.log"

    @property
    def events_path(self) -> Path:
        return self.dir() / "events.jsonl"

    @property
    def summary_path(self) -> Path:
        return self.dir() / "summary.json"


class AdapterStatus(str, enum.Enum):
    """Coding agent lifecycle: written, smoke-tested, then a person decides."""

    generating = "generating"
    smoke_test = "smoke_test"
    awaiting_approval = "awaiting_approval"
    approved = "approved"
    rejected = "rejected"
    failed = "failed"

    @property
    def active(self) -> bool:
        return self in (AdapterStatus.generating, AdapterStatus.smoke_test)


class CodedAdapter(SQLModel, JSONMixin, table=True):
    """A model builder the coding agent wrote for a model not in the catalog."""

    id: int | None = Field(default=None, primary_key=True)
    model: str = Field(index=True)
    description: str = Field(sa_column=Column(Text))
    study_id: int = Field(foreign_key="study.id", index=True)
    status: AdapterStatus = AdapterStatus.generating
    # One entry per attempt: code path and hash, static-check problems, smoke
    # run id and outcome, and the feedback handed to the next attempt.
    attempts_json: str = Field(default="[]", sa_column=Column(Text))
    code_path: str | None = None
    code_sha256: str | None = None
    weights_url: str | None = None
    summary: str | None = Field(default=None, sa_column=Column(Text))
    error: str | None = Field(default=None, sa_column=Column(Text))
    created_at: datetime = Field(default_factory=utcnow)
    decided_at: datetime | None = None

    @property
    def attempts(self) -> list[dict[str, Any]]:
        return self.loads(self.attempts_json) or []


class Role(str, enum.Enum):
    """member: everything except deciding about generated code and pod setup."""

    member = "member"
    admin = "admin"


class User(SQLModel, table=True):
    """A person who signs in. Created with `automl user add`, never over HTTP."""

    id: int | None = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True)
    password_hash: str
    role: Role = Role.member
    disabled: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class ApiToken(SQLModel, table=True):
    """A bearer token. Only its sha256 is stored, so a copied database can't sign in."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    token_sha256: str = Field(index=True, unique=True)
    label: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime



class GoalStatus(str, enum.Enum):
    waiting_for_dataset = "waiting_for_dataset"
    planning = "planning"
    ready = "ready"        # plan proposed, waiting for a person to queue it
    queued = "queued"      # plan's experiments are in the queue
    failed = "failed"


class StudyGoal(SQLModel, JSONMixin, table=True):
    """What a study was created for, and the experiment plan drafted for it.

    Its own table (not columns on Study) because there are no migrations:
    create_all adds new tables to an existing database but never new columns.
    """

    study_id: int = Field(foreign_key="study.id", primary_key=True)
    goal: str = Field(sa_column=Column(Text))
    candidate_json: str | None = Field(default=None, sa_column=Column(Text))
    status: GoalStatus = GoalStatus.waiting_for_dataset
    auto_queue: bool = False
    plan_json: str | None = Field(default=None, sa_column=Column(Text))
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def plan(self) -> dict[str, Any] | None:
        return self.loads(self.plan_json) if self.plan_json else None

    @property
    def candidate(self) -> dict[str, Any] | None:
        return self.loads(self.candidate_json) if self.candidate_json else None


_engine = None


def engine():
    global _engine
    if _engine is None:
        _engine = create_engine(
            get_settings().sqlalchemy_url(),
            connect_args={"check_same_thread": False, "timeout": 30},
        )
    return _engine


def init_db() -> None:
    SQLModel.metadata.create_all(engine())
    with Session(engine()) as s:
        s.exec(select(1))


def session() -> Session:
    return Session(engine())
