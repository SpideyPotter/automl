"""Training contract checks; real model tests run only in an opted-in GPU pod."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from automl.core.schemas import ModelConfig
from automl.training import get_adapter
from automl.training.catalog import TORCHVISION_MODELS
from automl.training.torchvision import read_boxes

ROOT = Path(__file__).resolve().parents[1]
GPU = pytest.mark.skipif(
    os.environ.get("AUTOML_GPU_TESTS") != "1", reason="GPU pod opt-in required"
)


@pytest.mark.parametrize("model", list(TORCHVISION_MODELS))
def test_engine_selection_and_batch(model):
    cfg = ModelConfig(model=model)
    assert cfg.engine == "torchvision"
    assert cfg.task == "object_detection"
    assert cfg.resolved(None)["batch"] == 2
    assert get_adapter(cfg.engine).name == "torchvision"


def test_existing_yolo_config():
    cfg = ModelConfig(model="yolo11n.pt")
    assert cfg.engine == "ultralytics"
    assert get_adapter(cfg.engine).name == "ultralytics"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "fcos_resnet50_fpn", "engine": "ultralytics"},
        {"model": "yolo11n.pt", "engine": "torchvision"},
        {"model": "fcos_resnet50_fpn", "args": {"mosaic": 1}},
        {"model": "fcos_resnet50_fpn", "args": {"optimizer": "RMSProp"}},
        {"model": "fcos_resnet50_fpn", "args": {"workers": -1}},
        {"model": "fcos_resnet50_fpn", "args": {"lr0": float("nan")}},
        {"model": "yolo11n-seg.pt"},
        {"model": "yolo11n.pt", "task": "classification"},
        {"model": "fcos_resnet50_fpn", "batch": 0},
    ],
)
def test_invalid_engine_configuration(kwargs):
    with pytest.raises(ValidationError):
        ModelConfig(**kwargs)


def test_box_conversion_and_background(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.5 0.5\n1 0.5 0.5 1 1\n")
    assert read_boxes(label, 100, 80, 2) == ([[25, 20, 75, 60], [0, 0, 100, 80]], [1, 2])
    label.write_text("")
    assert read_boxes(label, 100, 80, 2) == ([], [])


@pytest.mark.parametrize(
    "line", ["0 0.5 0.5 -1 1", "3 0.5 0.5 1 1", "0 nan 0.5 1 1", "0 0 0 1 1", "0 1 2 3 4 5"]
)
def test_rejects_bad_detection_labels(tmp_path, line):
    label = tmp_path / "a.txt"
    label.write_text(line)
    with pytest.raises(ValueError):
        read_boxes(label, 100, 80, 2)


def test_entrypoint_records_configuration_failure(tmp_path):
    (tmp_path / "config.yaml").write_text("model: invalid\n")
    result = subprocess.run(
        [sys.executable, str(ROOT / "trainer/train.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "failed"
    assert "Ultralytics model" in status["error"]


def _dataset(path):
    from PIL import Image, ImageDraw

    for split in ("train", "val"):
        (path / "images" / split).mkdir(parents=True)
        (path / "labels" / split).mkdir(parents=True)
        for index in range(2):
            image = Image.new("RGB", (64, 64), (40, 60, 80))
            ImageDraw.Draw(image).rectangle((16, 16, 48, 48), fill=(200, 100, 20))
            image.save(path / "images" / split / f"{index}.jpg")
            (path / "labels" / split / f"{index}.txt").write_text(
                "0 0.5 0.5 0.5 0.5\n" if index == 0 else ""
            )
    (path / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": ".", "train": "images/train", "val": "images/val", "names": ["object"]}
        )
    )


@GPU
@pytest.mark.parametrize("model", [*TORCHVISION_MODELS, "yolov8n.yaml", "rtdetr-l.yaml"])
def test_real_gpu_training_contract(tmp_path, model):
    import torch

    assert torch.cuda.is_available(), "Training checks must run in a GPU pod"
    _dataset(tmp_path / "dataset")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    args = {"epochs": 1, "imgsz": 64, "batch": 2, "workers": 0, "seed": 7}
    if model.endswith(".yaml"):
        args.update(amp=False, plots=False)
    if model.startswith("rtdetr-"):
        args["imgsz"] = 128
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": model,
                "engine": "auto",
                "task": "object_detection",
                "name": "smoke",
                "data": str(tmp_path / "dataset/data.yaml"),
                "device": "0",
                "pretrained": False,
                "train_args": args,
            }
        )
    )
    with (run_dir / "train.log").open("w") as log:
        result = subprocess.run(
            [sys.executable, str(ROOT / "trainer/train.py"), str(run_dir)],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=300,
            check=False,
        )
    assert result.returncode == 0, (run_dir / "train.log").read_text()[-7000:]
    assert json.loads((run_dir / "status.json").read_text())["state"] == "succeeded"
    summary = json.loads((run_dir / "summary.json").read_text())
    from automl.training.catalog import model_family

    assert summary["task"] == "object_detection"
    assert summary["family"] == model_family(model)
    assert summary["best_epoch"] == 1
    assert 0 <= summary["metrics"]["map50_95"] <= 1
    assert summary["params"] > 0
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert len([event for event in events if event["kind"] == "epoch"]) == 1
    assert events[-1]["kind"] == "done"
    engine = summary["engine"]
    best = next((run_dir / engine).glob("**/weights/best.pt"))
    assert best.stat().st_size > 0
    if engine == "torchvision":
        checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        assert checkpoint["class_names"] == ["object"]
        assert checkpoint["label_offset"] == 1


@GPU
@pytest.mark.parametrize("model", list(TORCHVISION_MODELS))
def test_pretrained_custom_class_head(model):
    import torch

    from automl.training.torchvision import build_model

    assert torch.cuda.is_available()
    checkpoint = ROOT / "weights" / TORCHVISION_MODELS[model]
    assert checkpoint.is_file(), f"prefetch required: {checkpoint.name}"
    network = (
        build_model(
            {"model": model, "pretrained": True, "weights_dir": str(ROOT / "weights")}, 2, 64
        )
        .cuda()
        .eval()
    )
    with torch.inference_mode():
        prediction = network([torch.zeros(3, 64, 64, device="cuda")])[0]
    assert set(prediction) >= {"boxes", "labels", "scores"}
    assert (prediction["labels"] <= 2).all()
    network.train()
    for module in network.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    losses = network(
        [torch.rand(3, 64, 64, device="cuda")],
        [
            {
                "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]], device="cuda"),
                "labels": torch.tensor([1], device="cuda"),
            }
        ],
    )
    loss = sum(losses.values())
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in network.parameters())


@GPU
@pytest.mark.parametrize("model", list(TORCHVISION_MODELS))
def test_pretrained_backbone_matches_torchvision_defaults(model):
    """Trainable BatchNorm with eps=0 statistics made Faster R-CNN diverge."""
    import torch
    from torchvision.ops import FrozenBatchNorm2d

    from automl.training.torchvision import build_model

    network = build_model(
        {"model": model, "pretrained": True, "weights_dir": str(ROOT / "weights")}, 2, 64
    )
    body = network.backbone.body
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in body.modules())
    assert any(isinstance(m, FrozenBatchNorm2d) for m in body.modules())
    for name, param in body.named_parameters():
        assert param.requires_grad == name.startswith(("layer2", "layer3", "layer4")), name


@GPU
def test_perfect_predictions_have_perfect_map():
    import torch

    from automl.training.torchvision import evaluate

    assert torch.cuda.is_available()

    class PerfectDetector:
        def eval(self):
            pass

        def __call__(self, images):
            assert images[0].is_cuda
            return [
                {
                    "boxes": torch.tensor([[1.0, 1.0, 10.0, 10.0]], device="cuda"),
                    "labels": torch.tensor([1], device="cuda"),
                    "scores": torch.tensor([0.99], device="cuda"),
                }
            ]

    target = {"boxes": torch.tensor([[1.0, 1.0, 10.0, 10.0]]), "labels": torch.tensor([1])}
    metrics, rows = evaluate(
        PerfectDetector(), [([torch.zeros(3, 16, 16)], [target])], torch.device("cuda"), ["object"]
    )
    assert metrics == {"map50": 1.0, "map50_95": 1.0}
    assert rows[0]["class_id"] == 0
    assert rows[0]["instances"] == 1
    assert rows[0]["map50"] == 1


@pytest.mark.parametrize(
    "model", ["rtdetr-l.pt", "rtdetr-x.pt", "rtdetr-l.yaml", "custom/rtdetr-project.yml"]
)
def test_rtdetr_model_configuration(model):
    from automl.training.catalog import model_family

    cfg = ModelConfig(model=model)
    assert cfg.engine == "ultralytics"
    assert cfg.resolved(None)["batch"] == 2
    assert model_family(model) == "rtdetr"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "rtdetr-l.pt", "pretrained": False},
        {"model": "yolo11n.pt", "pretrained": False},
        {"model": "rtdetr-l.yaml", "imgsz": 64},
        {"model": "rtdetr-l.pt", "engine": "torchvision"},
    ],
)
def test_invalid_rtdetr_configuration(kwargs):
    with pytest.raises(ValidationError):
        ModelConfig(**kwargs)


@pytest.mark.parametrize(
    "model,family", [("rtdetr-l.pt", "rtdetr"), ("rtdetr-l.yaml", "rtdetr"), ("yolo11n.pt", "yolo")]
)
def test_ultralytics_uses_family_constructor(tmp_path, monkeypatch, model, family):
    from types import SimpleNamespace

    from automl.training.events import EventWriter
    from automl.training.ultralytics import build_model

    calls = []

    def constructor(name):
        def build(reference):
            calls.append((name, reference))
            return SimpleNamespace(task="detect")

        return build

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=constructor("yolo"), RTDETR=constructor("rtdetr")),
    )
    weights = tmp_path / "weights"
    weights.mkdir()
    if model.endswith(".pt"):
        (weights / model).write_bytes(b"prefetched")
    events = EventWriter(tmp_path / "events.jsonl")
    try:
        build_model(
            {"model": model, "weights_dir": str(weights), "pretrained": model.endswith(".pt")},
            events,
        )
    finally:
        events.close()
    assert calls == [(family, str(weights / model) if model.endswith(".pt") else model)]


def test_custom_non_detection_architecture_is_rejected(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from automl.training.events import EventWriter
    from automl.training.ultralytics import build_model

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=lambda reference: SimpleNamespace(task="segment"), RTDETR=None),
    )
    events = EventWriter(tmp_path / "events.jsonl")
    try:
        with pytest.raises(ValueError, match="object_detection"):
            build_model({"model": "custom.yaml", "pretrained": False}, events)
    finally:
        events.close()


@GPU
@pytest.mark.parametrize("reference", ["rtdetr-l.pt", "rtdetr-x.pt"])
def test_rtdetr_pretrained_gpu_prediction(reference, tmp_path):
    import numpy as np
    import torch

    from automl.training.events import EventWriter
    from automl.training.ultralytics import build_model

    assert torch.cuda.is_available()
    assert (ROOT / "weights" / reference).is_file(), f"prefetch required: {reference}"
    events = EventWriter(tmp_path / "events.jsonl")
    try:
        model = build_model(
            {"model": reference, "pretrained": True, "weights_dir": str(ROOT / "weights")}, events
        )
        assert type(model).__name__ == "RTDETR"
        predictions = model.predict(
            np.zeros((128, 128, 3), dtype=np.uint8), imgsz=128, device="0", verbose=False
        )
    finally:
        events.close()
    assert len(predictions) == 1
    assert predictions[0].boxes is not None
    assert predictions[0].boxes.data.is_cuda
