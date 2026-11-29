"""Explicit validation choices preserve source data and evaluation boundaries."""
# ruff: noqa: F811 -- imported pytest fixtures
import json

import pytest
import yaml

from automl.api import service
from automl.core.db import Dataset, DatasetStatus, Run, RunState, Study, session
from automl.datasets.repair import missing_validation_options, repair_validation
from tests.test_scheduler import db  # noqa: F401


def broken_dataset(dataset_factory):
    root = dataset_factory(layout="roboflow")
    (root / "valid").rename(root / "test")
    return root


def test_training_split_preserves_source_test_and_labels(dataset_factory, tmp_path):
    source = broken_dataset(dataset_factory)
    source_yaml = (source / "data.yaml").read_text()
    options = missing_validation_options(source)
    assert options["train_count"] == 12
    assert options["test_count"] == 4
    revision, result = repair_validation(source, tmp_path, "source", "split_train")
    assert result.stats["splits"]["train"]["images"] == 9
    assert result.stats["splits"]["val"]["images"] == 3
    assert result.stats["splits"]["val"]["labelled"] == 3
    assert result.stats["splits"]["test"]["images"] == 4
    assert (source / "data.yaml").read_text() == source_yaml
    assert len(list((source / "train/images").glob("*.png"))) == 12
    manifest = json.loads((result.root / ".automl-validation-repair.json").read_text())
    assert manifest["seed"] == 42
    assert len(manifest["validation_images"]) == 3
    same_revision, same = repair_validation(source, tmp_path, "source", "split_train")
    assert same_revision == revision
    assert same.root == result.root


def test_using_test_removes_independent_test_split(dataset_factory, tmp_path):
    source = broken_dataset(dataset_factory)
    _, result = repair_validation(source, tmp_path, "source", "use_test")
    assert result.stats["splits"]["train"]["images"] == 12
    assert result.stats["splits"]["val"]["images"] == 4
    assert "test" not in result.stats["splits"]
    cfg = yaml.safe_load(result.data_yaml.read_text())
    assert "test" not in cfg
    assert cfg["val"] == "automl-validation/images"
    assert (source / "test").exists()


def test_valid_dataset_has_no_repair_options(dataset_factory):
    root = dataset_factory()
    assert missing_validation_options(root) is None
    with pytest.raises(ValueError, match="does not support"):
        repair_validation(root, root.parent, "source", "split_train")


def test_invalid_strategy_is_rejected(dataset_factory, tmp_path):
    source = broken_dataset(dataset_factory)
    with pytest.raises(ValueError, match="choose"):
        repair_validation(source, tmp_path, "source", "anything")


def create_failed_study(source):
    with session() as s:
        dataset = Dataset(url="https://example.com/archive.zip", url_hash="source",
                          path=str(source), status=DatasetStatus.failed, error="missing val")
        s.add(dataset)
        s.flush()
        study = Study(name="apple", dataset_id=dataset.id)
        other = Study(name="other", dataset_id=dataset.id)
        s.add(study)
        s.add(other)
        s.commit()
        return study.id, other.id, dataset.id


def test_repair_updates_only_selected_study_and_records_warning(db, dataset_factory):
    source = broken_dataset(dataset_factory)
    study_id, other_id, original_id = create_failed_study(source)
    result = service.repair_study_dataset(study_id, "use_test")
    assert result.status == DatasetStatus.ready
    assert result.id != original_id
    assert result.stats["validation_repair"]["strategy"] == "use_test"
    assert any("no independent test" in note for note in result.stats["warnings"])
    with session() as s:
        assert s.get(Study, other_id).dataset_id == original_id
        assert s.get(Dataset, original_id).status == DatasetStatus.failed
    with pytest.raises(ValueError, match="only a failed"):
        service.repair_study_dataset(study_id, "split_train")


def test_repair_cannot_change_completed_experiment_dataset(db, dataset_factory):
    source = broken_dataset(dataset_factory)
    study_id, _, _ = create_failed_study(source)
    with session() as s:
        s.add(Run(study_id=study_id, name="run", model="model.pt", config_json="{}",
                  state=RunState.succeeded))
        s.commit()
    with pytest.raises(ValueError, match="after an experiment has started"):
        service.repair_study_dataset(study_id, "split_train")


def test_ui_shows_both_choices_without_modifying_dataset(db, dataset_factory):
    from pathlib import Path

    from jinja2 import Environment, FileSystemLoader
    from automl.web import view
    templates = Environment(loader=FileSystemLoader(Path(__file__).resolve().parents[1] / "automl/web/templates"))
    view.register(templates)  # the app adds the same helpers to its environment
    source = broken_dataset(dataset_factory)
    study_id, _, original_id = create_failed_study(source)
    detail = service.study_detail(study_id)
    rendered = templates.get_template("study.html").render(
        **detail, health={}, error=None, nav="studies",
    )
    assert 'value="split_train"' in rendered
    assert 'value="use_test"' in rendered
    assert "Create 80/20 split" in rendered
    assert "no independent test set left" in rendered
    assert 'class="experiment-fields" disabled' in rendered
    with session() as s:
        assert s.get(Study, study_id).dataset_id == original_id


def test_repair_api_validates_strategy_and_repairs(db, dataset_factory):
    from pydantic import ValidationError

    from automl.api.app import repair_dataset
    from automl.core.schemas import DatasetRepair
    source = broken_dataset(dataset_factory)
    study_id, _, _ = create_failed_study(source)
    with pytest.raises(ValidationError):
        DatasetRepair(strategy="arbitrary")
    response = repair_dataset(study_id, DatasetRepair(strategy="split_train"))
    assert response["status"] == DatasetStatus.ready
