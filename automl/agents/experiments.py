"""Prepare a reviewable experiment plan using a study's validated dataset."""

import json

from pydantic import BaseModel, ConfigDict, Field, field_validator

from automl.analysis import assistant
from automl.core.config import get_settings
from automl.core.db import Dataset
from automl.core.schemas import ModelConfig
from automl.training import generated
from automl.training.catalog import RTDETR_MODELS, TORCHVISION_MODELS, YOLO_MODELS

SUPPORTED_MODELS = (*YOLO_MODELS, *RTDETR_MODELS, *TORCHVISION_MODELS)
MAX_EXPERIMENTS = 4


def supported_models() -> tuple[str, ...]:
    """The fixed catalog plus adapters the coding agent wrote and a person approved."""
    return (*SUPPORTED_MODELS, *sorted(generated.approved()))


class PlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)

    @field_validator("goal", mode="before")
    @classmethod
    def strip_goal(cls, value):
        return value.strip() if isinstance(value, str) else value


class ProposedExperiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str
    epochs: int = Field(ge=1, le=1000)
    imgsz: int = Field(ge=32, le=2048)
    batch: int | None = Field(default=None, ge=1)

    @field_validator("model")
    @classmethod
    def check_model(cls, model: str) -> str:
        if model not in supported_models():
            raise ValueError("choose a model from the training catalog")
        return model


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=1000)
    models: list[ProposedExperiment] = Field(max_length=MAX_EXPERIMENTS)


class ExperimentPlan(BaseModel):
    summary: str
    models: list[ModelConfig]


def prepare(dataset: Dataset, goal: str) -> ExperimentPlan:
    """Propose runs using dataset statistics and the supported model catalog."""
    ok, why = assistant.available()
    if not ok:
        raise assistant.AssistantUnavailable(why)

    import litellm

    settings = get_settings()
    stats = dataset.stats
    context = {
        "task": "object_detection",
        "dataset": {
            "classes": dataset.n_classes,
            "images_per_split": {
                split: info.get("images")
                for split, info in stats.get("splits", {}).items()
                if split in {"train", "val", "test"}
            },
            "sampled_boxes": stats.get("total_boxes"),
            "sampled_small_box_share": stats.get("box_size_share", {}).get("small_lt_1pct"),
        },
        "models": supported_models(),
        "goal": goal,
    }
    profile = settings.profile()
    context["max_batch"] = {m: _max_batch(m, profile) for m in context["models"]}
    system = (
        "Prepare a small object detection experiment plan for the supplied dataset. "
        "Use only the supplied model IDs. Respect the user's experiment count and settings "
        "within the supported limits. Explain the choices briefly. For comparisons, use "
        "comparable training settings unless the user asks to vary them. RT-DETR needs an "
        "image size of at least 128. Assume pretrained weights. Do not estimate GPU runtime. "
        "max_batch is the largest batch each model fits in GPU memory; never exceed it, and "
        "leave batch out to use that value. "
        "Return one JSON object with summary (a string) and models (an array of at most "
        f"{MAX_EXPERIMENTS} objects with model, epochs, imgsz, and optional batch). "
        "If the goal cannot be met with these models or settings, return an empty models "
        "array and explain why in the summary. Do not include markdown or other keys."
    )
    response = assistant._complete(
        litellm,
        settings.llm_model,
        [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(context)}],
        assistant._api_key(settings),
        with_tools=False,
        max_tokens=800,
    )
    content = response.choices[0].message.content if response.choices else None
    try:
        proposal = Proposal.model_validate_json(content or "")
        models = [ModelConfig.model_validate(item.model_dump()) for item in proposal.models]
        lowered = cap_batches(models, profile)
    except ValueError as exc:
        raise assistant.AssistantUnavailable(
            "The provider returned an invalid experiment plan. Try a more specific goal."
        ) from exc
    summary = proposal.summary
    if lowered:
        summary += " " + "; ".join(lowered) + "."
    return ExperimentPlan(summary=summary, models=models)


def _max_batch(model: str, profile) -> int | None:
    try:
        return ModelConfig(model=model).default_batch(profile)
    except ValueError:
        return None


def cap_batches(models: list[ModelConfig], profile) -> list[str]:
    """Fill in missing batches and lower any above the model's GPU limit.

    The profile's batch defaults are the largest batches known to fit on the
    GPU slice, so a proposal above one would run out of memory. Returns a
    note for each batch lowered, so the plan says what changed.
    """
    notes = []
    for model in models:
        limit = model.default_batch(profile)
        if model.batch is not None and model.batch > limit:
            notes.append(f"Batch for {model.model} lowered from {model.batch} to {limit} to fit the GPU")
            model.batch = limit
        elif model.batch is None:
            model.batch = limit
    return notes
