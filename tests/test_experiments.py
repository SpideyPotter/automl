"""Studies as containers: experiments are added over time, not fixed at creation."""

from __future__ import annotations

import pytest
from sqlmodel import select

from automl.api import service
from automl.core.db import Dataset, DatasetStatus, Run, RunState, Study, StudyStatus, session
from automl.core.schemas import ModelConfig, StudyCreate
from tests.test_scheduler import FakeBackend, db, make_scheduler, seed  # noqa: F401


@pytest.fixture
def no_download(monkeypatch):
    """Checkpoints are not fetched in tests; assume every name is valid."""
    monkeypatch.setattr(service.weights, "ensure_for_models", lambda models: {})
    return None


def _dataset(status=DatasetStatus.ready) -> int:
    with session() as s:
        ds = Dataset(url="http://x/d.zip", url_hash="hh", status=status, path="/tmp/d")
        s.add(ds)
        s.commit()
        s.refresh(ds)
        return ds.id


def test_study_can_be_created_with_no_experiments(db, no_download):
    ds_id = _dataset()
    study = service.create_study(StudyCreate(name="empty", dataset_id=ds_id))
    assert study.status is StudyStatus.pending
    with session() as s:
        assert s.exec(select(Run).where(Run.study_id == study.id)).all() == []


def test_experiments_accumulate_across_separate_calls(db, no_download):
    ds_id = _dataset()
    study = service.create_study(StudyCreate(name="s", dataset_id=ds_id))
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt")])
    service.add_experiments(
        study.id, [ModelConfig(model="yolo11n.pt"), ModelConfig(model="yolov8n.pt")]
    )
    with session() as s:
        runs = s.exec(select(Run).where(Run.study_id == study.id).order_by(Run.position)).all()
    assert [r.name for r in runs] == ["yolo11n-1", "yolo11n-2", "yolov8n-3"]
    assert [r.position for r in runs] == [0, 1, 2], "positions must keep extending"


def test_auto_names_never_collide_with_an_explicit_one(db, no_download):
    """A counter scoped to one request would eventually repeat a name."""
    ds_id = _dataset()
    study = service.create_study(StudyCreate(name="s", dataset_id=ds_id))
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt", name="yolo11n-2")])
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt")])
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt")])
    with session() as s:
        names = [r.name for r in s.exec(select(Run).where(Run.study_id == study.id)).all()]
    assert len(names) == len(set(names)), f"duplicate experiment names: {names}"


def test_explicit_duplicate_name_is_rejected(db, no_download):
    ds_id = _dataset()
    study = service.create_study(StudyCreate(name="s", dataset_id=ds_id))
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt", name="baseline")])
    with pytest.raises(ValueError, match="already exists"):
        service.add_experiments(study.id, [ModelConfig(model="yolov8n.pt", name="baseline")])


def test_same_model_twice_with_different_args_is_allowed(db, no_download):
    """The point of a study: iterate hyperparameters on one architecture."""
    ds_id = _dataset()
    study = service.create_study(StudyCreate(name="s", dataset_id=ds_id))
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt", args={"lr0": 0.01})])
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt", args={"lr0": 0.001})])
    with session() as s:
        runs = s.exec(select(Run).where(Run.study_id == study.id).order_by(Run.position)).all()
    assert runs[0].config["train_args"]["lr0"] == 0.01
    assert runs[1].config["train_args"]["lr0"] == 0.001


def test_adding_to_a_finished_study_reactivates_it(db, no_download):
    ds_id = _dataset()
    study = service.create_study(StudyCreate(name="s", dataset_id=ds_id))
    service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt")])
    with session() as s:
        st = s.get(Study, study.id)
        st.status = StudyStatus.done
        run = s.exec(select(Run).where(Run.study_id == study.id)).first()
        run.state = RunState.succeeded
        s.add(st)
        s.add(run)
        s.commit()

    service.add_experiments(study.id, [ModelConfig(model="yolov8n.pt")])
    with session() as s:
        assert s.get(Study, study.id).status is StudyStatus.pending

    # The scheduler should then pick up only the new experiment.
    be = FakeBackend(slots=1)
    make_scheduler(be).tick()
    assert len(be.submitted) == 1


def test_experiments_on_an_unknown_study_are_rejected(db, no_download):
    with pytest.raises(ValueError, match="no study"):
        service.add_experiments(999, [ModelConfig(model="yolo11n.pt")])


def test_experiments_rejected_when_the_dataset_failed(db, no_download):
    """Queueing against a dataset that will never be ready just stalls."""
    ds_id = _dataset(status=DatasetStatus.failed)
    with session() as s:
        ds = s.get(Dataset, ds_id)
        ds.error = "404 on download"
        s.add(ds)
        s.commit()
    study = service.create_study(StudyCreate(name="s", dataset_id=ds_id))
    with pytest.raises(ValueError, match="dataset failed"):
        service.add_experiments(study.id, [ModelConfig(model="yolo11n.pt")])


def test_a_typo_leaves_no_orphan_study(db, monkeypatch):
    """Checkpoints are validated before the study row is written."""
    monkeypatch.setattr(
        service.weights, "ensure_for_models",
        lambda models: {m: "WARNING: could not fetch" for m in models},
    )
    ds_id = _dataset()
    with pytest.raises(ValueError):
        service.create_study(
            StudyCreate(name="doomed", dataset_id=ds_id, models=[ModelConfig(model="yolo8n.pt")])
        )
    with session() as s:
        assert s.exec(select(Study).where(Study.name == "doomed")).all() == []
