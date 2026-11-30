"""From a goal in plain words to a study with a drafted experiment plan.

POST /datasets/search finds candidates; a person picks one; this module then
creates the study, waits in the background for the dataset to download and
validate, and asks the experiment planner for a plan using the same goal.

The plan is stored and shown for review. It is queued only when a person
presses Queue, or when the study was created with auto_queue=true. Either way
the GPU is never used for a dataset nobody chose.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any

from pydantic import BaseModel, Field, field_validator
from sqlmodel import select

from automl.analysis import assistant
from automl.core.config import get_settings
from automl.core.db import Dataset, DatasetStatus, GoalStatus, Study, StudyGoal, session, utcnow
from automl.core.schemas import DatasetCreate, ModelConfig, StudyCreate

log = logging.getLogger("automl.goal")

POLL_SECONDS = 3.0
WAIT_SECONDS = 2 * 3600  # a large Roboflow export can take a while


class GoalCandidate(BaseModel):
    """The search result the person picked. Only url is required."""

    url: str = Field(min_length=8, max_length=1000)
    source: str | None = None
    id: str | None = None
    title: str | None = Field(default=None, max_length=200)
    classes: list[str] = Field(default_factory=list, max_length=200)
    images: int | None = None
    license: str | None = Field(default=None, max_length=100)

    @field_validator("url")
    @classmethod
    def https_only(cls, url: str) -> str:
        url = url.strip()
        if not url.startswith(("https://", "http://")):
            raise ValueError("url must be an http(s) link")
        return url


class GoalStudyCreate(BaseModel):
    goal: str = Field(min_length=3, max_length=2000)
    candidate: GoalCandidate
    name: str | None = Field(default=None, max_length=80)
    auto_queue: bool = False

    @field_validator("goal", "name", mode="before")
    @classmethod
    def strip(cls, value):
        return value.strip() if isinstance(value, str) else value


def default_name(goal: str, title: str | None) -> str:
    words = re.findall(r"[a-z0-9]+", (title or goal).lower())
    return "-".join(words[:5])[:60] or "goal-study"


def to_json(row: StudyGoal | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "study_id": row.study_id,
        "goal": row.goal,
        "status": row.status,
        "auto_queue": row.auto_queue,
        "candidate": row.candidate,
        "plan": row.plan,
        "error": row.error,
        "updated_at": row.updated_at,
    }


def get(study_id: int) -> StudyGoal | None:
    with session() as s:
        return s.get(StudyGoal, study_id)


def _update(study_id: int, **fields) -> None:
    with session() as s:
        row = s.get(StudyGoal, study_id)
        if row is None:
            return
        for k, v in fields.items():
            setattr(row, k, v)
        row.updated_at = utcnow()
        s.add(row)
        s.commit()


def create(payload: GoalStudyCreate) -> Study:
    from automl.api import service

    c = payload.candidate
    study = service.create_study(StudyCreate(
        name=payload.name or default_name(payload.goal, c.title),
        dataset=DatasetCreate(url=c.url),
    ))
    with session() as s:
        s.add(StudyGoal(
            study_id=study.id, goal=payload.goal, auto_queue=payload.auto_queue,
            candidate_json=StudyGoal.dumps(c.model_dump()),
        ))
        s.commit()
    start(study.id)
    return study


def start(study_id: int) -> None:
    threading.Thread(target=_plan, args=(study_id,), name=f"goal-plan-{study_id}",
                     daemon=True).start()


def replan(study_id: int) -> StudyGoal:
    """Try again after a failure, e.g. the LLM was rate limited."""
    row = get(study_id)
    if row is None:
        raise LookupError("this study wasn't created from a goal")
    if row.status in (GoalStatus.waiting_for_dataset, GoalStatus.planning):
        raise ValueError("a plan is already being prepared")
    if row.status is GoalStatus.queued:
        raise ValueError("the plan was already queued; add more experiments from the study page")
    _update(study_id, status=GoalStatus.waiting_for_dataset, error=None, plan_json=None)
    start(study_id)
    return get(study_id)


def queue(study_id: int) -> list:
    """Queue the stored plan's experiments."""
    from automl.api import service

    with session() as s:
        row = s.get(StudyGoal, study_id)
        if row is None:
            raise LookupError("this study wasn't created from a goal")
        if row.status is GoalStatus.queued:
            raise ValueError("the plan was already queued")
        if row.status is not GoalStatus.ready or not row.plan or not row.plan.get("models"):
            raise ValueError("there is no plan to queue yet")
        # Claim it in the same transaction so a double press can't queue twice.
        row.status = GoalStatus.queued
        row.updated_at = utcnow()
        s.add(row)
        s.commit()
        plan = row.plan
    try:
        from automl.agents.experiments import cap_batches

        models = [ModelConfig.model_validate(m) for m in plan["models"]]
        # Plans drafted before the limit existed may still carry a batch too big for the GPU.
        cap_batches(models, get_settings().profile())
        return service.add_experiments(study_id, models)
    except Exception as exc:
        _update(study_id, status=GoalStatus.ready, error=f"could not queue: {exc}")
        raise


def _plan(study_id: int) -> None:
    from automl.agents import experiments

    deadline = time.monotonic() + WAIT_SECONDS
    try:
        while True:
            with session() as s:
                study = s.get(Study, study_id)
                row = s.get(StudyGoal, study_id)
                dataset = s.get(Dataset, study.dataset_id) if study else None
            if row is None or dataset is None:
                return
            if dataset.status is DatasetStatus.ready:
                break
            if dataset.status is DatasetStatus.failed:
                _update(study_id, status=GoalStatus.failed,
                        error=f"the dataset could not be prepared: {dataset.error or 'unknown error'}")
                return
            if time.monotonic() > deadline:
                _update(study_id, status=GoalStatus.failed,
                        error="the dataset took too long to download; press Try again")
                return
            time.sleep(POLL_SECONDS)

        _update(study_id, status=GoalStatus.planning)
        try:
            plan = experiments.prepare(dataset, row.goal)
        except assistant.AssistantUnavailable as exc:
            _update(study_id, status=GoalStatus.failed, error=f"planning failed: {exc}")
            return
        _update(study_id, status=GoalStatus.ready, error=None,
                plan_json=StudyGoal.dumps(plan.model_dump(mode="json")))
        if row.auto_queue and plan.models:
            queue(study_id)
    except Exception as exc:  # keep the thread from dying silently
        log.exception("goal planning for study %s failed", study_id)
        _update(study_id, status=GoalStatus.failed, error=f"{type(exc).__name__}: {exc}")


def recent(limit: int = 8) -> list[StudyGoal]:
    """Goals started most recently, for the agent page."""
    with session() as s:
        return list(s.exec(select(StudyGoal).order_by(StudyGoal.created_at.desc()).limit(limit)).all())


def by_study() -> dict[int, dict[str, Any]]:
    with session() as s:
        return {g.study_id: to_json(g) for g in s.exec(select(StudyGoal)).all()}


def recover() -> int:
    """After a restart, pick up plans that were waiting or in progress."""
    with session() as s:
        rows = s.exec(select(StudyGoal).where(StudyGoal.status.in_(
            [GoalStatus.waiting_for_dataset, GoalStatus.planning]))).all()
        ids = [r.study_id for r in rows]
    for study_id in ids:
        start(study_id)
    return len(ids)
