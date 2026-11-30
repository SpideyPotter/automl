"""Request/response models and engine-specific argument validation."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator, model_validator

from automl.training import generated
from automl.training.catalog import model_family, resolve_engine, validate_torchvision_args

# Only these reach YOLO.train(). An allow-list, not a block-list: Ultralytics
# accepts arbitrary kwargs and silently ignores typos, which would waste a
# GPU-hour before anyone noticed.
TRAIN_ARGS: set[str] = {
    "epochs",
    "imgsz",
    "batch",
    "optimizer",
    "lr0",
    "lrf",
    "momentum",
    "weight_decay",
    "warmup_epochs",
    "patience",
    "seed",
    "cos_lr",
    "close_mosaic",
    "mosaic",
    "mixup",
    "copy_paste",
    "scale",
    "degrees",
    "translate",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "erasing",
    "dropout",
    "label_smoothing",
    "freeze",
    "workers",
    "deterministic",
    "single_cls",
    "rect",
    "amp",
    "fraction",
    "multi_scale",
    "nbs",
    "box",
    "cls",
    "dfl",
}


class ModelConfig(BaseModel):
    """One run's worth of configuration."""

    model: str = Field(
        description="YOLO weights/architecture or a supported Torchvision detection model"
    )
    engine: Literal["auto", "ultralytics", "torchvision", "generated"] = "auto"
    task: Literal["object_detection"] = "object_detection"
    name: str | None = None
    pretrained: bool = True
    epochs: int = Field(100, ge=1, le=1000)
    imgsz: int = Field(640, ge=32, le=2048)
    batch: int | None = Field(None, ge=1, description="None means profile default by model scale")
    args: dict[str, Any] = Field(
        default_factory=dict, description="Extra engine-specific training arguments"
    )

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

    @model_validator(mode="after")
    def _check_adapter(self):
        self.engine = resolve_engine(self.model, self.engine)
        if self.engine == "generated":
            entry = generated.lookup(self.model)
            if entry is None:
                raise ValueError(f"{self.model!r} is not an approved generated adapter")
            if self.pretrained and not entry.get("weights"):
                raise ValueError(
                    f"{self.model!r} has no pretrained checkpoint; set pretrained=false"
                )
        if self.engine in ("torchvision", "generated"):
            validate_torchvision_args(self.args)
        elif not self.pretrained and self.model.endswith(".pt"):
            raise ValueError("pretrained=false requires an architecture YAML, not a .pt checkpoint")
        if model_family(self.model) == "rtdetr" and self.imgsz < 128:
            raise ValueError("RT-DETR requires imgsz >= 128 for its default 300 detection queries")
        return self

    def default_batch(self, profile) -> int:
        """The batch this model trains at on the profile's GPU.

        RT-DETR and the Torchvision detectors need far more memory per image
        than YOLO, so they stay at 2; YOLO goes by its scale letter.
        """
        if self.engine in ("torchvision", "generated") or model_family(self.model) == "rtdetr":
            return 2
        return profile.default_batch(self.model)

    def resolved(self, profile) -> dict[str, Any]:
        """Resolve shared controls before passing options to the selected engine."""
        out = dict(self.args)
        out.update(
            epochs=self.epochs,
            imgsz=self.imgsz,
            batch=self.batch if self.batch is not None else self.default_batch(profile),
            pretrained=self.pretrained,
        )
        if self.engine in ("torchvision", "generated"):
            validate_torchvision_args(out)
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
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def _nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()

    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class SignIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)
    label: str | None = Field(None, max_length=80, description="which device, e.g. 'Pixel 8'")


class AdapterRequest(BaseModel):
    """Ask the coding agent to write a builder for a model not in the catalog."""

    model: str = Field(min_length=3, max_length=64, description="new model id, e.g. ssdlite320_mobilenet_v3_large")
    description: str = Field(min_length=1, max_length=2000)


class DatasetRepair(BaseModel):
    strategy: Literal["split_train", "use_test"]
