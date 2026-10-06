"""Request/response models and the Ultralytics argument allow-list."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

# Only these reach YOLO.train(). An allow-list, not a block-list: Ultralytics
# accepts arbitrary kwargs and silently ignores typos, which would waste a
# GPU-hour before anyone noticed.
TRAIN_ARGS: set[str] = {
    "epochs", "imgsz", "batch", "optimizer", "lr0", "lrf", "momentum",
    "weight_decay", "warmup_epochs", "patience", "seed", "cos_lr", "close_mosaic",
    "mosaic", "mixup", "copy_paste", "scale", "degrees", "translate", "shear",
    "perspective", "flipud", "fliplr", "hsv_h", "hsv_s", "hsv_v", "erasing",
    "dropout", "label_smoothing", "freeze", "workers", "deterministic",
    "single_cls", "rect", "amp", "fraction", "multi_scale", "nbs", "box", "cls", "dfl",
}


class ModelConfig(BaseModel):
    """One run's worth of configuration."""

    model: str = Field(description="yolov8n.pt, yolo11s.yaml, yolo26n.pt, or a custom YAML")
    name: str | None = None
    pretrained: bool = True
    epochs: int = Field(100, ge=1, le=1000)
    imgsz: int = Field(640, ge=32, le=2048)
    batch: int | None = Field(None, description="None means profile default by model scale")
    args: dict[str, Any] = Field(default_factory=dict, description="Extra Ultralytics args")

    @field_validator("args")
    @classmethod
    def _check_args(cls, v: dict[str, Any]) -> dict[str, Any]:
        unknown = set(v) - TRAIN_ARGS
        if unknown:
            raise ValueError(
                f"not allow-listed Ultralytics train args: {sorted(unknown)}. "
                f"Allowed: {sorted(TRAIN_ARGS)}"
            )
        return v

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        if not v.endswith((".pt", ".yaml", ".yml")):
            raise ValueError("model must end in .pt (weights) or .yaml/.yml (architecture)")
        return v

    def resolved(self, profile) -> dict[str, Any]:
        """Flatten to the kwargs the trainer will pass to YOLO.train()."""
        out = dict(self.args)
        out.update(
            epochs=self.epochs,
            imgsz=self.imgsz,
            batch=self.batch if self.batch is not None else profile.default_batch(self.model),
            pretrained=self.pretrained,
        )
        return out


class DatasetCreate(BaseModel):
    url: str
    source: Literal["auto", "http", "roboflow", "huggingface", "gdrive"] = "auto"


def _check_unique(models: list[ModelConfig]) -> list[ModelConfig]:
    names = [m.name for m in models if m.name]
    if len(names) != len(set(names)):
        raise ValueError("experiment names within a study must be unique")
    return models


UniqueModels = Annotated[list[ModelConfig], AfterValidator(_check_unique)]


class StudyCreate(BaseModel):
    """A study is a dataset plus the experiments run against it.

    models may be empty: a study is created first, then experiments are added
    to it one at a time, which is what makes iterating on a dataset cheap.
    """

    name: str
    dataset: DatasetCreate | None = None
    dataset_id: int | None = None
    models: UniqueModels = Field(default_factory=list)


class ExperimentCreate(BaseModel):
    """Add one or more experiments to an existing study."""

    models: UniqueModels = Field(min_length=1)


class LeaderboardRow(BaseModel):
    run_id: int
    name: str
    model: str
    state: str
    map50: float | None = None
    map50_95: float | None = None
    precision: float | None = None
    recall: float | None = None
    params: int | None = None
    gflops: float | None = None
    best_epoch: int | None = None
    train_seconds: float | None = None
    epochs_done: int = 0
    # Ranking by mAP alone always crowns the biggest model, which is poor
    # advice when the next person waits behind it on one GPU slice.
    map_per_gflop: float | None = None
    map_per_mparam: float | None = None
    minutes: float | None = None
    # Gap between the best epoch and the last one: a large gap means the run
    # peaked early and then drifted, which is worth seeing on the board.
    epochs_past_best: int | None = None
    queue_position: int | None = None
    failure: str | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
