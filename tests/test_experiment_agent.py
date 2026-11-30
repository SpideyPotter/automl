"""The planning endpoint validates proposals before they can reach the queue."""
# ruff: noqa: F811 -- imported pytest fixture

import json
import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlmodel import select

from automl.agents.experiments import PlanRequest
from automl.analysis import assistant
from automl.api import service
from automl.api.app import add_experiments, prepare_experiments
from automl.core.db import Dataset, DatasetStatus, Run, RunState, Study, session
from automl.core.schemas import ExperimentCreate
from tests.test_scheduler import db, seed  # noqa: F401


@pytest.fixture
def planning_study(db):
    study_id = seed(models=())
    with session() as s:
        dataset = s.get(Dataset, s.get(Study, study_id).dataset_id)
        dataset.stats_json = Dataset.dumps({"splits": {"train": {"images": 20, "dir": "/private"}}})
        s.add(dataset)
        s.commit()
    return study_id


def mock_provider(monkeypatch, content):
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(assistant, "available", lambda: (True, "ready"))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=complete))
    return requests


def test_prepare_then_queue(planning_study, monkeypatch):
    requests = mock_provider(monkeypatch, json.dumps({
        "summary": "Compare two detector families.",
        "models": [
            {"model": "yolo11n.pt", "epochs": 20, "imgsz": 640},
            {"model": "fasterrcnn_resnet50_fpn", "epochs": 20, "imgsz": 640},
        ],
    }))
    monkeypatch.setattr(service, "_prefetch_or_raise", lambda models: {})
    plan = prepare_experiments(planning_study, PlanRequest(goal="Compare two detectors"))
    models = plan.model_dump()["models"]
    assert [(model["engine"], model["batch"]) for model in models] == [
        ("ultralytics", 4), ("torchvision", 2),
    ]
    context = json.loads(requests[0]["messages"][1]["content"])
    assert context["dataset"]["images_per_split"] == {"train": 20}
    assert "/private" not in requests[0]["messages"][1]["content"]
    with session() as s:
        assert s.exec(select(Run)).all() == []

    result = add_experiments(planning_study, ExperimentCreate.model_validate({"models": models}))
    assert len(result["created"]) == 2
    with session() as s:
        assert [run.state for run in s.exec(select(Run)).all()] == [RunState.queued] * 2


@pytest.mark.parametrize("model,imgsz", [("unknown.pt", 640), ("rtdetr-l.pt", 64)])
def test_rejects_incompatible_proposals(planning_study, monkeypatch, model, imgsz):
    mock_provider(monkeypatch, json.dumps({
        "summary": "Proposed run",
        "models": [{"model": model, "epochs": 10, "imgsz": imgsz}],
    }))
    with pytest.raises(HTTPException) as error:
        prepare_experiments(planning_study, PlanRequest(goal="Try a detector"))
    assert error.value.status_code == 503
    with session() as s:
        assert s.exec(select(Run)).all() == []


def test_waits_for_preparation(planning_study, monkeypatch):
    requests = mock_provider(monkeypatch, None)
    with session() as s:
        dataset = s.get(Dataset, s.get(Study, planning_study).dataset_id)
        dataset.status = DatasetStatus.validating
        s.add(dataset)
        s.commit()
    with pytest.raises(HTTPException) as error:
        prepare_experiments(planning_study, PlanRequest(goal="Try a detector"))
    assert error.value.status_code == 409
    assert requests == []


def test_plan_lowers_a_batch_above_the_model_limit(planning_study, monkeypatch):
    requests = mock_provider(monkeypatch, json.dumps({
        "summary": "Compare RT-DETR with YOLO.",
        "models": [
            {"model": "rtdetr-l.pt", "epochs": 20, "imgsz": 640, "batch": 16},
            {"model": "yolo11n.pt", "epochs": 20, "imgsz": 640, "batch": 2},
        ],
    }))
    plan = prepare_experiments(planning_study, PlanRequest(goal="Compare RT-DETR and YOLO"))
    assert [m.batch for m in plan.models] == [2, 2]  # lowered; a smaller batch is kept
    assert "rtdetr-l.pt lowered from 16 to 2" in plan.summary
    context = json.loads(requests[0]["messages"][1]["content"])
    assert context["max_batch"]["rtdetr-l.pt"] == 2
    assert context["max_batch"]["yolo11n.pt"] == 4
