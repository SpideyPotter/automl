"""Business logic shared by the JSON API and the HTML views."""

from __future__ import annotations

import fcntl
import json
import logging
import threading
from pathlib import Path
from typing import Any

import yaml
from sqlmodel import select

from automl.core.config import get_settings
from automl.core.db import Dataset, DatasetStatus, Run, RunState, Study, StudyStatus, session
from automl.core.failures import classify, summarise
from automl.core.schemas import LeaderboardRow, ModelConfig, StudyCreate
from automl.datasets import weights
from automl.datasets.adapters import prepare
from automl.datasets.fetch import detect_source, fetch, url_hash
from automl.training import generated
from automl.training.catalog import model_family

log = logging.getLogger("automl.service")

# Hidden study that holds the coding agent's smoke-test runs, one per dataset.
# Keeping them out of real studies keeps 1-epoch results off leaderboards and
# reports, while still letting them queue for the GPU like any other run.
SANDBOX_STUDY = "__adapter-smoke__"


def recover_datasets() -> int:
    """Resume preparation interrupted by a control-plane restart.

    Called by the scheduler owner before accepting new API traffic.
    """
    with session() as s:
        interrupted = s.exec(select(Dataset).where(Dataset.status.in_([
            DatasetStatus.pending, DatasetStatus.fetching, DatasetStatus.validating,
        ]))).all()
        ids = [ds.id for ds in interrupted]
        for ds in interrupted:
            ds.status = DatasetStatus.fetching
            ds.error = None
            s.add(ds)
        s.commit()
    for dataset_id in ids:
        threading.Thread(target=_fetch_and_validate, args=(dataset_id,), daemon=True).start()
    return len(ids)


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

        result = prepare(path)
        with session() as s:
            ds = s.get(Dataset, dataset_id)
            ds.path = str(result.root)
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
    prefetch = weights.ensure_for_models([m.model for m in models if m.engine == "ultralytics"])
    for model in models:
        if model.engine == "torchvision" and model.pretrained:
            ok, detail = weights.ensure_torchvision(model.model)
            if not ok:
                raise ValueError(detail)
            prefetch[model.model] = detail
        if model.engine == generated.ENGINE and model.pretrained:
            entry = generated.lookup(model.model) or {}
            ok, detail = weights.ensure_pytorch_checkpoint(entry.get("weights") or "")
            if not ok:
                raise ValueError(detail)
            prefetch[model.model] = detail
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
                        "engine": mc.engine,
                        "family": model_family(mc.model),
                        "task": mc.task,
                        "pretrained": mc.pretrained,
                        "train_args": mc.resolved(profile),
                        "prefetch": prefetch.get(mc.model),
                        **(
                            {"adapter": generated.run_config(generated.lookup(mc.model))}
                            if mc.engine == generated.ENGINE
                            else {}
                        ),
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


def retry_failed(study_id: int, run_ids: list[int] | None = None) -> list[Run]:
    """Queue a fresh copy of failed runs, with the same model and settings.

    The failed run stays as history (its logs explain what went wrong) and is
    marked with the copy's id, so it isn't offered for retry twice.
    """
    with session() as s:
        study = s.get(Study, study_id)
        if not study:
            raise ValueError(f"no study {study_id}")
        runs = s.exec(select(Run).where(Run.study_id == study_id)).all()
        taken = {r.name for r in runs}
        next_pos = max((r.position for r in runs), default=-1) + 1
        wanted = set(run_ids) if run_ids else None
        failed = [r for r in runs if r.state is RunState.failed and not r.config.get("retried_as")
                  and (wanted is None or r.id in wanted)]
        if not failed:
            raise ValueError("no failed runs to retry")
        created = []
        for offset, old in enumerate(sorted(failed, key=lambda r: r.position)):
            base = old.name.removesuffix("-retry")
            name, n = f"{base}-retry", 2
            while name in taken:
                name, n = f"{base}-retry{n}", n + 1
            taken.add(name)
            config = {k: v for k, v in old.config.items() if k != "retried_as"}
            run = Run(study_id=study_id, name=name, model=old.model, position=next_pos + offset,
                      state=RunState.queued, config_json=Run.dumps(config))
            s.add(run)
            created.append((old, run))
        study.status = StudyStatus.pending
        s.add(study)
        s.commit()
        for old, run in created:
            s.refresh(run)
            config = old.config
            config["retried_as"] = run.id
            old.config_json = Run.dumps(config)
            s.add(old)
        s.commit()
        out = [run for _, run in created]
        for run in out:
            s.refresh(run)
        return out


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
        studies = [
            st for st in s.exec(select(Study).order_by(Study.id.desc())).all()
            if st.name != SANDBOX_STUDY
        ]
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


def monitoring_snapshot(days: int = 7) -> dict[str, Any]:
    """Live numbers for the Monitoring page, straight from the database."""
    from datetime import timedelta

    from automl.core.db import utcnow

    since = utcnow() - timedelta(days=days)

    def aware(dt):
        return dt if dt is None or dt.tzinfo else dt.replace(tzinfo=since.tzinfo)

    with session() as s:
        sandbox = {st.id for st in s.exec(select(Study).where(Study.name == SANDBOX_STUDY)).all()}
        runs = [r for r in s.exec(select(Run)).all() if r.study_id not in sandbox]
        datasets = s.exec(select(Dataset)).all()
        studies = {st.id: st.name for st in s.exec(select(Study)).all()}
    states: dict[str, int] = {}
    for r in runs:
        states[r.state.value] = states.get(r.state.value, 0) + 1
    # A run that failed before it started may have no finish time; use creation.
    recent = [r for r in runs if r.state.value not in ("queued", "submitted", "running")
              and aware(r.finished_at or r.created_at) >= since]
    finished = [r for r in recent if r.state is RunState.succeeded]
    failed_recent = [r for r in recent if r.state is RunState.failed]
    gpu_seconds = sum(r.train_seconds or 0 for r in finished)
    active = sorted((r for r in runs if r.state.value in ("queued", "submitted", "running")),
                    key=lambda r: (r.state.value != "running", r.position, r.id))
    ds_states: dict[str, int] = {}
    for d in datasets:
        ds_states[d.status.value] = ds_states.get(d.status.value, 0) + 1
    return {
        "days": days,
        "states": states,
        "active": [{"run": r, "study": studies.get(r.study_id, "")} for r in active[:10]],
        "finished": len(finished),
        "failed": len(failed_recent),
        "failed_runs": failed_recent,
        "gpu_hours": round(gpu_seconds / 3600, 1),
        "datasets": ds_states,
    }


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
    args_path = run.dir() / "torchvision" / "args.yaml"
    if not args_path.exists():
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
            "engine": run.config.get("engine", "ultralytics"),
            "family": run.config.get("family", model_family(run.model)),
            "task": run.config.get("task", "object_detection"),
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
    if run.config.get("engine") in ("torchvision", generated.ENGINE):
        checkpoint = run.dir() / "torchvision" / "weights" / "best.pt"
        return checkpoint if checkpoint.is_file() else None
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
            "dataset_repair": _dataset_repair_options(dataset, runs),
        }


def repair_study_dataset(study_id: int, strategy: str) -> Dataset:
    """Create a repaired revision and attach only this study to it."""
    from automl.datasets.repair import repair_validation

    settings = get_settings()
    with (settings.root / ".dataset-repair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with session() as s:
            study = s.get(Study, study_id)
            if study is None:
                raise ValueError("no such study")
            runs = s.exec(select(Run).where(Run.study_id == study_id)).all()
            if any(run.state != RunState.queued for run in runs):
                raise ValueError("create a new study to change the dataset after an experiment has started")
            original = s.get(Dataset, study.dataset_id)
            if not original or original.status != DatasetStatus.failed or not original.path:
                raise ValueError("only a failed, downloaded dataset can be repaired")
            revision, result = repair_validation(
                Path(original.path), settings.data_dir, original.url_hash, strategy,
            )
            repaired = s.exec(select(Dataset).where(Dataset.url_hash == revision)).first()
            if repaired is None:
                manifest = json.loads((result.root / ".automl-validation-repair.json").read_text())
                result.stats["validation_repair"] = manifest
                result.stats["warnings"].append(manifest["note"])
                repaired = Dataset(
                    url=original.url, source=original.source, url_hash=revision,
                    path=str(result.root), status=DatasetStatus.ready,
                    n_classes=len(result.class_names),
                    class_names_json=Dataset.dumps(result.class_names),
                    stats_json=Dataset.dumps(result.stats),
                )
                s.add(repaired)
                s.flush()
            study.dataset_id = repaired.id
            s.add(study)
            s.commit()
            s.refresh(repaired)
            return repaired


def _dataset_repair_options(dataset, runs):
    from automl.datasets.repair import missing_validation_options

    if (dataset and dataset.path and dataset.status == DatasetStatus.failed
            and all(run.state == RunState.queued for run in runs)):
        return missing_validation_options(Path(dataset.path))
    return None
