"""Business logic shared by the JSON API and the HTML views."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import yaml

from sqlmodel import select

from idts.core.config import get_settings
from idts.core.db import Dataset, DatasetStatus, Run, RunState, Study, StudyStatus, session
from idts.core.failures import classify, summarise
from idts.core.schemas import LeaderboardRow, ModelConfig, StudyCreate
from idts.datasets import weights
from idts.datasets.fetch import detect_source, fetch, url_hash
from idts.datasets.validate import validate

log = logging.getLogger("idts.service")


def register_dataset(url: str, source: str = "auto") -> Dataset:
    """Create (or reuse) a dataset row and start fetching in the background."""
    h = url_hash(url)
    with session() as s:
        existing = s.exec(select(Dataset).where(Dataset.url_hash == h)).first()
        if existing and existing.status in (DatasetStatus.ready, DatasetStatus.fetching):
            return existing
        ds = existing or Dataset(url=url, url_hash=h, source=detect_source(url) if source == "auto" else source)
        ds.status = DatasetStatus.fetching
        ds.error = None
        s.add(ds)
        s.commit()
        s.refresh(ds)
        ds_id = ds.id

    threading.Thread(target=_fetch_and_validate, args=(ds_id,), daemon=True).start()
    with session() as s:
        return s.get(Dataset, ds_id)


def _fetch_and_validate(dataset_id: int) -> None:
    with session() as s:
        ds = s.get(Dataset, dataset_id)
        url, source = ds.url, ds.source
    try:
        path, resolved_source = fetch(url, source)
        with session() as s:
            ds = s.get(Dataset, dataset_id)
            ds.path = str(path)
            ds.source = resolved_source
            ds.status = DatasetStatus.validating
            s.add(ds)
            s.commit()

        result = validate(path)
        with session() as s:
            ds = s.get(Dataset, dataset_id)
            ds.class_names_json = Dataset.dumps(result.class_names)
            ds.n_classes = len(result.class_names)
            ds.stats_json = Dataset.dumps(result.stats)
            ds.status = DatasetStatus.ready
            ds.error = None
            s.add(ds)
            s.commit()
        log.info("dataset %s ready at %s", dataset_id, path)
    except Exception as exc:
        log.exception("dataset %s failed", dataset_id)
        with session() as s:
            ds = s.get(Dataset, dataset_id)
            ds.status = DatasetStatus.failed
            ds.error = f"{type(exc).__name__}: {exc}"
            s.add(ds)
            s.commit()


def _prefetch_or_raise(models: list[ModelConfig]) -> dict[str, str]:
    """Download checkpoints on the host and refuse names that do not exist.

    Queueing a run whose weights cannot load wastes the GPU and surfaces as a
    pod traceback minutes later, so this is a hard error, not a warning.
    """
    prefetch = weights.ensure_for_models([m.model for m in models])
    unfetchable = [m for m, detail in prefetch.items() if detail.startswith("WARNING")]
    if unfetchable:
        parts = []
        for model in unfetchable:
            tip = weights.suggest(model)
            parts.append(
                f"{model!r} could not be downloaded"
                + (f" - did you mean {' or '.join(repr(t) for t in tip)}?" if tip else "")
            )
        raise ValueError(
            "; ".join(parts)
            + ". Checkpoint names need the full family prefix (e.g. 'yolov8n.pt', not "
            "'yolo8n.pt'). To train an architecture from scratch instead, pass a "
            "'.yaml' and set pretrained=false."
        )
    return prefetch


def _unique_name(existing: set[str], model: str, index: int) -> str:
    """Name an experiment without colliding with ones already in the study.

    Experiments are added over time, so a counter scoped to this request would
    eventually repeat a name.
    """
    stem = model.rsplit(".", 1)[0].rsplit("/", 1)[-1]
    candidate = f"{stem}-{index}"
    n = index
    while candidate in existing:
        n += 1
        candidate = f"{stem}-{n}"
    return candidate


def add_experiments(study_id: int, models: list[ModelConfig]) -> list[Run]:
    """Queue more experiments against a study's existing dataset."""
    profile = get_settings().profile()
    with session() as s:
        study = s.get(Study, study_id)
        if not study:
            raise ValueError(f"no study {study_id}")
        dataset = s.get(Dataset, study.dataset_id)
        if dataset and dataset.status is DatasetStatus.failed:
            raise ValueError(f"the study's dataset failed to prepare: {dataset.error}")
        existing = s.exec(select(Run).where(Run.study_id == study_id)).all()
        taken = {r.name for r in existing}
        next_pos = max((r.position for r in existing), default=-1) + 1

    prefetch = _prefetch_or_raise(models)

    created: list[Run] = []
    with session() as s:
        for offset, mc in enumerate(models):
            name = mc.name or _unique_name(taken, mc.model, len(taken) + 1)
            if name in taken:
                raise ValueError(f"an experiment named {name!r} already exists in this study")
            taken.add(name)
            run = Run(
                study_id=study_id,
                name=name,
                model=mc.model,
                position=next_pos + offset,
                state=RunState.queued,
                config_json=Run.dumps(
                    {
                        "pretrained": mc.pretrained,
                        "train_args": mc.resolved(profile),
                        "prefetch": prefetch.get(mc.model),
                    }
                ),
            )
            s.add(run)
            created.append(run)
        # A study that had finished is active again once work is added.
        study = s.get(Study, study_id)
        study.status = StudyStatus.pending
        s.add(study)
        s.commit()
        for run in created:
            s.refresh(run)
    return created


def create_study(payload: StudyCreate) -> Study:
    """Create a study. Experiments are optional here and can be added later."""
    if payload.dataset_id is not None:
        with session() as s:
            ds = s.get(Dataset, payload.dataset_id)
            if not ds:
                raise ValueError(f"no dataset {payload.dataset_id}")
            dataset_id = ds.id
    elif payload.dataset is not None:
        ds = register_dataset(payload.dataset.url, payload.dataset.source)
        dataset_id = ds.id
    else:
        raise ValueError("provide either dataset_id or dataset")

    # Validate checkpoints before the study row exists, so a typo does not
    # leave an orphan study behind.
    if payload.models:
        _prefetch_or_raise(payload.models)

    with session() as s:
        study = Study(name=payload.name, dataset_id=dataset_id, status=StudyStatus.pending)
        s.add(study)
        s.commit()
        s.refresh(study)
        study_id = study.id

    if payload.models:
        add_experiments(study_id, payload.models)

    with session() as s:
        return s.get(Study, study_id)


def leaderboard(study_id: int, queue: dict[int, int] | None = None) -> list[LeaderboardRow]:
    """Ranked by mAP50-95 then mAP50, with unfinished runs last.

    Ports the comparison table from AgriLab's collect_experiment_results.py and
    adds cost-normalised columns.
    """
    queue = queue or {}
    with session() as s:
        runs = s.exec(select(Run).where(Run.study_id == study_id)).all()

    rows = []
    for r in runs:
        row = LeaderboardRow(
            run_id=r.id,
            name=r.name,
            model=r.model,
            state=r.state.value,
            map50=r.map50,
            map50_95=r.map50_95,
            precision=r.precision,
            recall=r.recall,
            params=r.params,
            gflops=r.gflops,
            best_epoch=r.best_epoch,
            train_seconds=r.train_seconds,
            epochs_done=r.epochs_done,
            queue_position=queue.get(r.id),
            failure=summarise(r.error),
        )
        if r.map50_95 is not None:
            if r.gflops:
                row.map_per_gflop = round(r.map50_95 / r.gflops, 5)
            if r.params:
                row.map_per_mparam = round(r.map50_95 / (r.params / 1e6), 5)
        if r.train_seconds:
            row.minutes = round(r.train_seconds / 60, 1)
        if r.best_epoch is not None and r.epochs_done:
            row.epochs_past_best = max(0, r.epochs_done - r.best_epoch)
        rows.append(row)

    rows.sort(key=lambda r: (r.map50_95 is None, -(r.map50_95 or 0), -(r.map50 or 0)))
    return rows


def study_summaries() -> list[dict[str, Any]]:
    """One row per study for the studies list: counts and best result so far.

    Computed here rather than in the template so the list stays one query per
    study instead of a leaderboard build per card.
    """
    out: list[dict[str, Any]] = []
    with session() as s:
        studies = s.exec(select(Study).order_by(Study.id.desc())).all()
        datasets = {d.id: d for d in s.exec(select(Dataset)).all()}
        for st in studies:
            runs = s.exec(select(Run).where(Run.study_id == st.id)).all()
            scored = [r for r in runs if r.map50_95 is not None]
            best = max(scored, key=lambda r: r.map50_95) if scored else None
            counts: dict[str, int] = {}
            for r in runs:
                counts[r.state.value] = counts.get(r.state.value, 0) + 1
            out.append(
                {
                    "study": st,
                    "dataset": datasets.get(st.dataset_id),
                    "n_experiments": len(runs),
                    "counts": counts,
                    "active": sum(
                        counts.get(k, 0) for k in ("queued", "submitted", "running")
                    ),
                    "best_map50_95": best.map50_95 if best else None,
                    "best_name": best.name if best else None,
                    "models": sorted({r.model for r in runs}),
                }
            )
    return out


def run_detail(run_id: int) -> dict[str, Any]:
    """Everything the run page needs, including the reproducibility record."""
    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            raise ValueError(f"no run {run_id}")
        study = s.get(Study, run.study_id)
        dataset = s.get(Dataset, study.dataset_id) if study else None

    summary = {}
    if run.summary_path.exists():
        try:
            summary = json.loads(run.summary_path.read_text())
        except (json.JSONDecodeError, OSError):
            summary = {}

    # Reproducibility: what exactly produced this number. Ultralytics writes
    # the fully-resolved argument set, which includes defaults we never set.
    resolved_args = {}
    args_path = next(run.dir().glob("ultralytics/*/args.yaml"), None)
    if args_path:
        try:
            resolved_args = yaml.safe_load(args_path.read_text()) or {}
        except (yaml.YAMLError, OSError):
            resolved_args = {}

    return {
        "run": run,
        "study": study,
        "dataset": dataset,
        "summary": summary,
        "per_class": summary.get("per_class") or [],
        "diagnosis": classify(run.error),
        "resolved_args": resolved_args,
        "artifacts": list_artifacts(run),
        "provenance": {
            "dataset_url": dataset.url if dataset else None,
            "dataset_hash": dataset.url_hash if dataset else None,
            "seed": resolved_args.get("seed"),
            "image": get_settings().profile().k8s.image
            if get_settings().profile().k8s
            else "local subprocess",
            "profile": get_settings().profile_name,
            "weights": summary.get("model"),
        },
    }


# Images Ultralytics writes that are worth showing, in the order they help.
ARTIFACT_ORDER = [
    ("confusion_matrix_normalized.png", "Confusion matrix (normalised)"),
    ("confusion_matrix.png", "Confusion matrix"),
    ("BoxPR_curve.png", "Precision-recall curve"),
    ("BoxF1_curve.png", "F1 / confidence"),
    ("BoxP_curve.png", "Precision / confidence"),
    ("BoxR_curve.png", "Recall / confidence"),
    ("results.png", "Training curves (Ultralytics)"),
    ("val_batch0_pred.jpg", "Validation predictions"),
    ("val_batch0_labels.jpg", "Validation ground truth"),
    ("labels.jpg", "Label distribution"),
    ("train_batch0.jpg", "Training batch (augmented)"),
]


def list_artifacts(run: Run) -> list[dict[str, str]]:
    """Plots and image grids already on disk that the UI can simply serve."""
    base = run.dir()
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for sub in ("ultralytics/val", *[f"ultralytics/{run.name}"]):
        d = base / sub
        if not d.is_dir():
            continue
        for filename, label in ARTIFACT_ORDER:
            if filename in seen:
                continue
            if (d / filename).exists():
                seen.add(filename)
                out.append({"path": f"{sub}/{filename}", "label": label})
    return out


def best_weights(run: Run) -> Path | None:
    return next(run.dir().glob("ultralytics/*/weights/best.pt"), None)


def study_detail(study_id: int, queue: dict[int, int] | None = None) -> dict[str, Any]:
    with session() as s:
        study = s.get(Study, study_id)
        if not study:
            raise ValueError(f"no study {study_id}")
        dataset = s.get(Dataset, study.dataset_id)
        runs = s.exec(
            select(Run).where(Run.study_id == study_id).order_by(Run.position, Run.id)
        ).all()
        return {
            "study": study,
            "dataset": dataset,
            "runs": runs,
            "leaderboard": leaderboard(study_id, queue),
        }
