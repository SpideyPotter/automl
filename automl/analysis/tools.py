"""Exact answers about a study, computed from the database and run files.

Every number a report or an assistant quotes comes from here. Keeping the
numeric path deterministic is the point: an LLM that reads these results can
describe them, but cannot invent them.

These are also the tool definitions the v2 assistant calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sqlmodel import select

from automl.core.db import Dataset, Run, RunState, Study, session


def _runs(study_id: int) -> list[Run]:
    with session() as s:
        return list(
            s.exec(select(Run).where(Run.study_id == study_id).order_by(Run.position, Run.id)).all()
        )


def _scored(study_id: int) -> list[Run]:
    return [r for r in _runs(study_id) if r.map50_95 is not None]


def get_leaderboard(study_id: int) -> list[dict[str, Any]]:
    """Finished runs, best mAP50-95 first, with cost columns."""
    rows = []
    for r in sorted(_scored(study_id), key=lambda r: -r.map50_95):
        rows.append(
            {
                "run_id": r.id,
                "name": r.name,
                "model": r.model,
                "map50_95": r.map50_95,
                "map50": r.map50,
                "precision": r.precision,
                "recall": r.recall,
                "params": r.params,
                "gflops": r.gflops,
                "minutes": round(r.train_seconds / 60, 1) if r.train_seconds else None,
                "map_per_gflop": round(r.map50_95 / r.gflops, 5) if r.gflops else None,
                "best_epoch": r.best_epoch,
                "epochs_done": r.epochs_done,
            }
        )
    return rows


def get_metric_curve(run_id: int, metric: str = "map50_95") -> list[dict[str, Any]]:
    """Per-epoch history from events.jsonl."""
    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            return []
        path = run.events_path
    if not path.exists():
        return []
    out = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("kind") != "epoch":
            continue
        value = rec.get(metric)
        if value is None and metric in (rec.get("losses") or {}):
            value = rec["losses"][metric]
        out.append({"epoch": rec.get("epoch"), "value": value})
    return out


def per_class_ap(run_id: int) -> list[dict[str, Any]]:
    with session() as s:
        run = s.get(Run, run_id)
        if not run or not run.summary_path.exists():
            return []
    try:
        return json.loads(run.summary_path.read_text()).get("per_class") or []
    except (json.JSONDecodeError, OSError):
        return []


def resolved_args(run_id: int) -> dict[str, Any]:
    """Fully resolved Ultralytics arguments, as actually used."""
    import yaml

    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            return {}
        path = next(run.dir().glob("ultralytics/*/args.yaml"), None)
    if not path:
        return {}
    try:
        return yaml.safe_load(path.read_text()) or {}
    except (yaml.YAMLError, OSError):
        return {}


# Incidental arguments: paths and run bookkeeping that differ by construction
# and say nothing about the experiment.
#
# 'model' and 'seed' are deliberately NOT here. The architecture is usually the
# whole point of a comparison, and a differing seed means the gap may be noise
# rather than a result - both belong in the diff.
BORING_ARGS = {
    "name", "project", "save_dir", "data", "exist_ok", "device", "time", "resume",
}


def compare_runs(run_a: int, run_b: int) -> dict[str, Any]:
    """Metric deltas, the argument diff, and per-class movement."""
    with session() as s:
        a, b = s.get(Run, run_a), s.get(Run, run_b)
        if not a or not b:
            raise ValueError("both runs must exist")
        pair = {"a": {"run_id": a.id, "name": a.name, "model": a.model},
                "b": {"run_id": b.id, "name": b.name, "model": b.model}}

    metrics: dict[str, Any] = {}
    for key in ("map50_95", "map50", "precision", "recall", "gflops", "params", "train_seconds"):
        va, vb = getattr(a, key), getattr(b, key)
        if va is not None and vb is not None:
            metrics[key] = {"a": va, "b": vb, "delta": round(vb - va, 6)}

    args_a, args_b = resolved_args(run_a), resolved_args(run_b)
    diff = {}
    for key in sorted(set(args_a) | set(args_b)):
        if key in BORING_ARGS:
            continue
        va, vb = args_a.get(key), args_b.get(key)
        if va != vb:
            diff[key] = {"a": va, "b": vb}

    pc_a = {c["class"]: c for c in per_class_ap(run_a)}
    pc_b = {c["class"]: c for c in per_class_ap(run_b)}
    per_class = []
    for name in sorted(set(pc_a) | set(pc_b)):
        va = (pc_a.get(name) or {}).get("map50_95")
        vb = (pc_b.get(name) or {}).get("map50_95")
        if va is not None and vb is not None:
            per_class.append(
                {
                    "class": name,
                    "a": va,
                    "b": vb,
                    "delta": round(vb - va, 5),
                    "instances": (pc_b.get(name) or {}).get("instances"),
                }
            )
    per_class.sort(key=lambda c: -abs(c["delta"]))

    return {
        "runs": pair,
        "metrics": metrics,
        "args_diff": diff,
        "identical_args": len(set(args_a) & set(args_b)) - len(diff),
        "per_class": per_class,
    }


@dataclass
class Convergence:
    """Heuristic read of a training curve. Thresholds are stated, not tuned."""

    run_id: int
    epochs: int = 0
    best_epoch: int | None = None
    best_value: float | None = None
    epochs_past_best: int = 0
    final_value: float | None = None
    # Improvement over the last quarter of training, as a share of the best.
    tail_gain: float | None = None
    verdict: str = "unknown"
    detail: str = ""
    notes: list[str] = field(default_factory=list)


def convergence(run_id: int, metric: str = "map50_95") -> Convergence:
    """Did the run plateau, peak early, or stop while still improving?

    The actionable question is whether more epochs would have helped, which is
    the most common reason a study's numbers are lower than they should be.
    """
    curve = [p for p in get_metric_curve(run_id, metric) if p["value"] is not None]
    c = Convergence(run_id=run_id, epochs=len(curve))
    if len(curve) < 3:
        c.verdict = "too_short"
        c.detail = f"only {len(curve)} epoch(s) recorded; nothing to read from the curve"
        return c

    values = [p["value"] for p in curve]
    best_i = max(range(len(values)), key=lambda i: values[i])
    c.best_epoch = curve[best_i]["epoch"]
    c.best_value = round(values[best_i], 5)
    c.final_value = round(values[-1], 5)
    c.epochs_past_best = len(values) - 1 - best_i

    quarter = max(1, len(values) // 4)
    tail_start = values[-quarter - 1] if len(values) > quarter else values[0]
    gain = values[-1] - tail_start
    c.tail_gain = round(gain, 5)
    rel = gain / c.best_value if c.best_value else 0.0

    if best_i >= len(values) - 2 and rel > 0.02:
        c.verdict = "still_improving"
        c.detail = (
            f"peaked at the last epoch and gained {gain:+.4f} over the final "
            f"{quarter} epoch(s) — more epochs would likely help"
        )
    elif c.epochs_past_best >= max(3, len(values) // 3) and c.final_value < c.best_value * 0.97:
        c.verdict = "overfitting"
        c.detail = (
            f"best at epoch {c.best_epoch} then fell to {c.final_value:.4f} over "
            f"{c.epochs_past_best} further epochs — consider early stopping or stronger augmentation"
        )
    elif abs(rel) <= 0.02:
        c.verdict = "plateaued"
        c.detail = (
            f"flat over the final {quarter} epoch(s) ({gain:+.4f}) — "
            f"more epochs are unlikely to help"
        )
    else:
        c.verdict = "improving_slowly"
        c.detail = f"still rising but slowly ({gain:+.4f} over the final {quarter} epoch(s))"

    if c.epochs <= 10:
        c.notes.append(
            f"only {c.epochs} epochs — short runs are noisy, so treat small gaps between runs with caution"
        )
    return c


def dataset_profile(study_id: int) -> dict[str, Any]:
    """Dataset facts that change how the results should be read."""
    with session() as s:
        study = s.get(Study, study_id)
        if not study:
            raise ValueError(f"no study {study_id}")
        ds = s.get(Dataset, study.dataset_id)
    if not ds:
        return {}
    stats = ds.stats or {}
    splits = stats.get("splits", {})
    names = ds.class_names
    return {
        "dataset_id": ds.id,
        "url": ds.url,
        "source": ds.source,
        "status": ds.status.value,
        "n_classes": ds.n_classes,
        "class_names": names,
        "placeholder_names": bool(names) and all(n.startswith("class_") for n in names),
        "train_images": splits.get("train", {}).get("images"),
        "val_images": splits.get("val", {}).get("images"),
        "total_boxes": stats.get("total_boxes"),
        "imbalance_ratio": stats.get("imbalance_ratio"),
        "class_counts": stats.get("class_counts", {}),
        "box_size_share": stats.get("box_size_share"),
        "missing_labels": sum(v.get("missing_labels", 0) for v in splits.values()),
        "background_only": sum(v.get("background_only", 0) for v in splits.values()),
        "warnings": stats.get("warnings", []),
    }


def study_state(study_id: int) -> dict[str, Any]:
    """Counts by state, so an assistant knows what is still pending."""
    runs = _runs(study_id)
    counts: dict[str, int] = {}
    for r in runs:
        counts[r.state.value] = counts.get(r.state.value, 0) + 1
    return {
        "study_id": study_id,
        "n_runs": len(runs),
        "counts": counts,
        "unfinished": sum(
            counts.get(k, 0) for k in ("queued", "submitted", "running")
        ),
        "failures": [
            {"run_id": r.id, "name": r.name, "error": (r.error or "").splitlines()[0]}
            for r in runs
            if r.state is RunState.failed
        ],
    }


# Name -> callable, for the assistant's tool-calling loop in layer B.
TOOLS = {
    "get_leaderboard": get_leaderboard,
    "get_metric_curve": get_metric_curve,
    "per_class_ap": per_class_ap,
    "compare_runs": compare_runs,
    "resolved_args": resolved_args,
    "dataset_profile": dataset_profile,
    "study_state": study_state,
}
