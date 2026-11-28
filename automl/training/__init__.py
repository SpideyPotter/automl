"""Training engines are loaded lazily; API processes never import torch."""

from pathlib import Path
from typing import Any, Protocol

from automl.training.events import EventWriter


class TrainingAdapter(Protocol):
    name: str
    task: str

    def train(self, cfg: dict[str, Any], run_dir: Path, events: EventWriter) -> dict[str, Any]: ...


def get_adapter(engine: str) -> TrainingAdapter:
    if engine == "ultralytics":
        from automl.training.ultralytics import UltralyticsAdapter

        return UltralyticsAdapter()
    if engine == "torchvision":
        from automl.training.torchvision import TorchvisionAdapter

        return TorchvisionAdapter()
    if engine == "generated":
        from automl.training.generated import GeneratedAdapter

        return GeneratedAdapter()
    raise ValueError(f"unknown training engine: {engine}")
