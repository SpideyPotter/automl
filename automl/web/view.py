"""What the web pages call things, and small layout helpers.

Every page uses these words for states, so a run is "Training" on the study
page, the run page and the studies list alike. The words describe what is
happening for the person, not the scheduler's internal state names.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlparse

from automl.core.failures import classify, summarise

RUN_WORDS = {
    "queued": ("Waiting", "wait"),
    "submitted": ("Starting", "wait"),
    "running": ("Training", "run"),
    "succeeded": ("Finished", "ok"),
    "failed": ("Failed", "bad"),
    "cancelled": ("Cancelled", "off"),
}
DATASET_WORDS = {
    "pending": ("Downloading", "wait"),
    "fetching": ("Downloading", "wait"),
    "validating": ("Checking", "wait"),
    "ready": ("Ready", "ok"),
    "failed": ("Needs attention", "bad"),
}
ACTIVE = ("queued", "submitted", "running")


def _value(state: Any) -> str:
    return getattr(state, "value", state) or ""


def run_word(state: Any) -> str:
    return RUN_WORDS.get(_value(state), (_value(state).capitalize(), "off"))[0]


def run_tone(state: Any) -> str:
    return RUN_WORDS.get(_value(state), ("", "off"))[1]


def dataset_word(state: Any) -> tuple[str, str]:
    return DATASET_WORDS.get(_value(state), (_value(state).capitalize(), "off"))


def study_phase(dataset: Any, runs: list[Any], goal: dict | None = None,
                counts: dict[str, int] | None = None) -> tuple[str, str]:
    """One phrase for where a study stands, and its tone.

    `counts` (state -> n) can stand in for `runs` when only counts are known.
    """
    if counts is None:
        counts = {}
        for r in runs:
            counts[_value(r.state)] = counts.get(_value(r.state), 0) + 1
    ds = _value(getattr(dataset, "status", None))
    if ds == "failed":
        return "Dataset needs attention", "bad"
    if ds in ("pending", "fetching", "validating"):
        return "Preparing dataset", "wait"
    if counts.get("running"):
        return "Training", "run"
    if counts.get("queued") or counts.get("submitted"):
        return "Waiting for the GPU", "wait"
    if goal:
        g = _value(goal.get("status"))
        if g == "ready":
            return "Plan ready to review", "run"
        if g in ("waiting_for_dataset", "planning"):
            return "Drafting experiments", "wait"
    total = sum(counts.values())
    if not total:
        return "No experiments yet", "off"
    if counts.get("succeeded"):
        return "Finished", "ok"
    return "Failed", "bad"


def failure_groups(runs: list[Any]) -> list[dict[str, Any]]:
    """Failed runs grouped by cause, biggest group first.

    Runs already retried are left out: their copy carries on in the queue.
    """
    groups: dict[str, dict[str, Any]] = {}
    for r in runs:
        if _value(r.state) != "failed" or (r.config or {}).get("retried_as"):
            continue
        d = classify(r.error)
        key = d.kind if d else (summarise(r.error) or "unknown")
        g = groups.setdefault(key, {
            "kind": key,
            "message": d.message if d else (summarise(r.error) or "The run failed without an error message"),
            "hint": d.hint if d else None,
            "runs": [],
        })
        g["runs"].append(r)
    return sorted(groups.values(), key=lambda g: -len(g["runs"]))


def tradeoff_chart(rows: list[Any], width: int = 640, height: int = 260) -> dict[str, Any] | None:
    """Accuracy against compute for finished runs, laid out for an inline SVG.

    GFLOPs go on a log axis: the catalog spans ~6 to ~250, and a linear axis
    would squash every small model into one corner. The frontier joins runs no
    other run beats on both accuracy and compute.
    """
    # A run that scored exactly 0 detected nothing (a broken run, not a data
    # point); plotting it would stretch the axis and flatten every real one.
    rows = [r if hasattr(r, "map50_95") else SimpleNamespace(**r) for r in rows]
    pts = [r for r in rows if r.map50_95 and r.gflops]
    if len(pts) < 2:
        return None
    pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 36
    xs = [math.log10(r.gflops) for r in pts]
    lo_x, hi_x = math.floor(min(xs) * 4) / 4, math.ceil(max(xs) * 4) / 4
    if hi_x - lo_x < 0.5:
        lo_x, hi_x = lo_x - 0.25, hi_x + 0.25
    ys = [r.map50_95 for r in pts]
    lo_y = max(0.0, math.floor((min(ys) - 0.02) * 20) / 20)
    hi_y = min(1.0, math.ceil((max(ys) + 0.02) * 20) / 20)
    if hi_y - lo_y < 0.1:
        hi_y = min(1.0, lo_y + 0.1)

    def px(gf: float) -> float:
        return pad_l + (math.log10(gf) - lo_x) / (hi_x - lo_x) * (width - pad_l - pad_r)

    def py(m: float) -> float:
        return pad_t + (hi_y - m) / (hi_y - lo_y) * (height - pad_t - pad_b)

    # Frontier: sort by compute, keep each run that beats every cheaper one.
    frontier, best = [], -1.0
    for r in sorted(pts, key=lambda r: (r.gflops, -r.map50_95)):
        if r.map50_95 > best:
            frontier.append(r)
            best = r.map50_95
    on_front = {r.run_id for r in frontier}
    top = max(pts, key=lambda r: r.map50_95)

    x_ticks = []
    for decade in range(math.floor(lo_x), math.ceil(hi_x) + 1):
        for mult in (1, 2, 5):
            v = mult * 10**decade
            if lo_x <= math.log10(v) <= hi_x:
                x_ticks.append({"x": round(px(v), 1), "label": f"{v:g}"})
    y_ticks = []
    step = 0.05 if hi_y - lo_y <= 0.4 else 0.1
    v = math.ceil(lo_y / step) * step
    while v <= hi_y + 1e-9:
        y_ticks.append({"y": round(py(v), 1), "label": f"{v:.2f}"})
        v += step

    return {
        "width": width, "height": height,
        "plot": {"l": pad_l, "r": width - pad_r, "t": pad_t, "b": height - pad_b},
        "points": [{
            "x": round(px(r.gflops), 1), "y": round(py(r.map50_95), 1),
            "name": r.name, "run_id": r.run_id, "map": r.map50_95, "gflops": r.gflops,
            "front": r.run_id in on_front, "top": r.run_id == top.run_id,
        } for r in pts],
        "frontier": " ".join(f"{px(r.gflops):.1f},{py(r.map50_95):.1f}" for r in frontier),
        "labels": [{"x": round(px(r.gflops), 1), "y": round(py(r.map50_95), 1), "name": r.name,
                    "map": r.map50_95} for r in frontier],
        "x_ticks": x_ticks, "y_ticks": y_ticks,
    }


DATASET_PROBLEMS = [
    (r"Version number \d+ is not found|version.*not found",
     "Roboflow has no such version of this dataset",
     "Open the dataset on Roboflow, pick a version, and use the link that ends in /dataset/<number>."),
    (r"could not locate a val image directory|no usable validation",
     "The export has no validation images",
     "Open the study to make a validation split from the training images, or export again with one."),
    (r"no data\.yaml|expected one dataset format",
     "AutoMl couldn't recognise the dataset layout",
     "Export it as YOLO, COCO or Pascal VOC, or use a Hugging Face dataset stored as Parquet."),
    (r"HTTP 40[13]|gated|private",
     "The dataset needs a login or is private",
     "Use a public link, or for Roboflow check AUTOML_ROBOFLOW_API_KEY."),
    (r"HTTP 404|not found",
     "The link doesn't point at a dataset",
     "Check the link opens in a browser and points at a zip, Roboflow version or Hugging Face repo."),
    (r"No space left|Errno 28",
     "The disk filled up while downloading",
     "Free space on the shared volume, then create the study again."),
]


def dataset_problem(error: str | None) -> tuple[str, str | None] | None:
    """A plain explanation and a next step for a failed dataset."""
    if not error:
        return None
    for pattern, message, hint in DATASET_PROBLEMS:
        if re.search(pattern, error, re.IGNORECASE):
            return message, hint
    first = error.strip().splitlines()[0]
    return first.split(": ", 1)[-1][:200], None


def dataset_name(dataset: Any) -> str:
    """A readable name from a dataset link.

    The last piece of the URL is often useless: Roboflow links end in the
    version number ('/dataset/5') or a query string, so name them by project.
    """
    url = getattr(dataset, "url", None) or ""
    parsed = urlparse(url)
    parts = [unquote(p) for p in parsed.path.split("/") if p]
    host = (parsed.hostname or "").lower()
    if "roboflow" in host and len(parts) >= 2:
        version = parts[3] if len(parts) > 3 and parts[2] == "dataset" and parts[3].isdigit() else None
        return f"{parts[1]} v{version}" if version else parts[1]
    if "huggingface.co" in host:
        repo = [p for p in parts if p != "datasets"]
        if len(repo) >= 2:
            return repo[1]
    if parts:
        name = parts[-1]
        return re.sub(r"\.(zip|tar|tgz|tar\.gz|gz)$", "", name, flags=re.IGNORECASE) or name
    return f"dataset {getattr(dataset, 'id', '')}".strip()


CURVE_WORDS = {
    "still_improving": ("Still improving", "run"),
    "improving_slowly": ("Improving slowly", "wait"),
    "plateaued": ("Levelled off", "ok"),
    "overfitting": ("Got worse later", "bad"),
    "too_short": ("Too short to tell", "off"),
    "unknown": ("Not enough data", "off"),
}


def curve_word(verdict: str | None) -> tuple[str, str]:
    return CURVE_WORDS.get(verdict or "unknown", ((verdict or "").replace("_", " ").capitalize(), "off"))


def register(env) -> None:
    from automl.web.samples import sample

    env.globals.update(dataset_sample=sample, curve_word=curve_word, dataset_problem=dataset_problem, dataset_name=dataset_name, run_word=run_word, run_tone=run_tone, dataset_word=dataset_word,
                       study_phase=study_phase, failure_groups=failure_groups,
                       tradeoff_chart=tradeoff_chart, ACTIVE=ACTIVE)
