"""Control-plane integration for mixed training engines (run in the GPU pod)."""

from __future__ import annotations

import hashlib

import pytest
import yaml

from automl.api import service
from automl.api.app import training_models
from automl.backends.k8s import K8sBackend
from automl.core.config import get_settings
from automl.core.db import Dataset, DatasetStatus, Run, session
from automl.core.profile import ClusterProfile
from automl.core.schemas import ModelConfig, StudyCreate
from automl.scheduler import prepare_run_dir
from tests.test_scheduler import db  # noqa: F401


@pytest.mark.usefixtures("db")
def test_mixed_engines_keep_config_and_artifacts(monkeypatch):
    prefetched = []
    monkeypatch.setattr(service.weights, "ensure_for_models", lambda models: {})
    monkeypatch.setattr(
        service.weights,
        "ensure_torchvision",
        lambda model: (prefetched.append(model) is None, "cached"),
    )
    settings = get_settings()
    with session() as s:
        ds = Dataset(
            url="https://example.com/d.zip",
            url_hash="mixed",
            path=str(settings.data_dir / "mixed"),
            status=DatasetStatus.ready,
            class_names_json='["leaf"]',
        )
        s.add(ds)
        s.commit()
        s.refresh(ds)
        dataset_id = ds.id
    study = service.create_study(StudyCreate(name="mixed", dataset_id=dataset_id))
    created = service.add_experiments(
        study.id,
        [
            ModelConfig(model="yolo11n.pt"),
            ModelConfig(model="fcos_resnet50_fpn", epochs=1),
            ModelConfig(model="retinanet_resnet50_fpn", pretrained=False),
            ModelConfig(model="rtdetr-l.pt", epochs=1),
        ],
    )
    assert prefetched == ["fcos_resnet50_fpn"]
    with session() as s:
        ds = s.get(Dataset, dataset_id)
        run = s.get(Run, created[1].id)
        run_dir = prepare_run_dir(run, ds, settings.profile())
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        assert cfg["engine"] == "torchvision"
        assert cfg["task"] == "object_detection"
        assert cfg["train_args"]["batch"] == 2
        assert cfg["class_names"] == ["leaf"]
        checkpoint = run_dir / "torchvision/weights/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        assert service.best_weights(run) == checkpoint
        (run_dir / "torchvision/args.yaml").write_text("optimizer: SGD\nlr0: 0.005\n")
    with session() as s:
        run = s.get(Run, created[3].id)
        ds = s.get(Dataset, dataset_id)
        directory = prepare_run_dir(run, ds, settings.profile())
        config = yaml.safe_load((directory / "config.yaml").read_text())
        assert config["engine"] == "ultralytics"
        assert config["family"] == "rtdetr"
        assert config["train_args"]["batch"] == 2
    detail = service.run_detail(created[1].id)
    assert detail["resolved_args"]["optimizer"] == "SGD"
    assert detail["provenance"]["engine"] == "torchvision"


def test_catalog_exposes_detection_capabilities():
    catalog = training_models()
    assert catalog["tasks"] == ["object_detection"]
    assert {engine["name"] for engine in catalog["engines"]} == {"ultralytics", "torchvision", "generated"}
    assert len(catalog["engines"][1]["models"]) == 3
    ultralytics = catalog["engines"][0]
    assert ultralytics["families"] == ["yolo", "rtdetr"]
    assert {"rtdetr-l.pt", "rtdetr-x.pt"} <= set(ultralytics["models"])


@pytest.mark.usefixtures("db")
def test_setup_marker_tracks_dependency_changes(monkeypatch):
    settings = get_settings()
    (settings.root / "trainer").mkdir()
    (settings.root / "k8s").mkdir()
    (settings.root / ".local").mkdir()
    requirements = settings.root / "trainer/requirements-pod.txt"
    script = settings.root / "k8s/setup.sh"
    requirements.write_text("torchmetrics\n")
    script.write_text("echo setup\n")
    profile = ClusterProfile.model_validate(
        {
            "name": "gpu",
            "backend": "k8s",
            "k8s": {
                "namespace": "test",
                "gpu_resource": "nvidia.com/gpu",
                "image": "test",
            },
        }
    )
    backend = K8sBackend(profile)
    marker = backend.setup_marker_path()
    marker.touch()  # Older installations had an empty marker.
    calls = []
    monkeypatch.setattr(backend, "ensure_pod", lambda: None)

    def install(command, timeout):
        calls.append(command)
        marker.write_text(
            hashlib.sha256(requirements.read_bytes() + script.read_bytes()).hexdigest()
        )
        return 0, "installed"

    monkeypatch.setattr(backend, "exec", install)
    assert backend.ensure_setup() == "installed"
    assert backend.ensure_setup() == "already set up"
    requirements.write_text("torchmetrics\npycocotools\n")
    assert backend.ensure_setup() == "installed"
    assert len(calls) == 2
