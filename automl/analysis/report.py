"""A study report built from exact numbers, with no LLM involved.

Every statement here is derived from the database or the run files, so the
report is correct by construction. The v2 assistant sits on top of the same
tools and adds natural language, not new facts.

Findings carry a severity so the UI can order them, and the thresholds behind
each one are stated in the text rather than hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from automl.analysis import tools

Severity = Literal["headline", "finding", "caution", "next"]


@dataclass
class Finding:
    kind: Severity
    title: str
    detail: str


@dataclass
class Report:
    study_id: int
    study_name: str
    findings: list[Finding] = field(default_factory=list)
    leaderboard: list[dict[str, Any]] = field(default_factory=list)
    dataset: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    convergence: dict[int, tools.Convergence] = field(default_factory=dict)

    def of(self, kind: Severity) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]


def _pct(a: float, b: float) -> str:
    """b relative to a, as a percentage."""
    if not a:
        return "n/a"
    return f"{(b - a) / a * 100:+.1f}%"


def build(study_id: int) -> Report:
    from automl.core.db import Study, session

    with session() as s:
        study = s.get(Study, study_id)
        if not study:
            raise ValueError(f"no study {study_id}")
        name = study.name

    board = tools.get_leaderboard(study_id)
    profile = tools.dataset_profile(study_id)
    state = tools.study_state(study_id)
    rep = Report(
        study_id=study_id, study_name=name, leaderboard=board, dataset=profile, state=state
    )
    rep.convergence = {row["run_id"]: tools.convergence(row["run_id"]) for row in board}

    _verdict(rep)
    _efficiency(rep)
    _convergence_findings(rep)
    _ranking_confounded(rep)
    _per_class(rep)
    _dataset_cautions(rep)
    _failures(rep)
    _next_steps(rep)
    return rep


def _verdict(rep: Report) -> None:
    board = rep.leaderboard
    if not board:
        rep.findings.append(
            Finding(
                "headline",
                "No finished experiments yet",
                f"{rep.state['n_runs']} experiment(s) recorded, "
                f"{rep.state['unfinished']} still in flight."
                if rep.state["n_runs"]
                else "Queue an experiment to get a result.",
            )
        )
        return

    best = board[0]
    if len(board) == 1:
        rep.findings.append(
            Finding(
                "headline",
                f"{best['name']} reached mAP50-95 {best['map50_95']:.4f}",
                f"{best['model']} over {best['epochs_done']} epochs. "
                "A single experiment gives no comparison — queue a second model "
                "against the same dataset to learn anything about the choice.",
            )
        )
        return

    second = board[1]
    gap = best["map50_95"] - second["map50_95"]
    rep.findings.append(
        Finding(
            "headline",
            f"{best['name']} wins at mAP50-95 {best['map50_95']:.4f}",
            f"Ahead of {second['name']} ({second['map50_95']:.4f}) by {gap:.4f} "
            f"({_pct(second['map50_95'], best['map50_95'])}). "
            f"{len(board)} experiments finished.",
        )
    )

    # A gap smaller than run-to-run noise is not a result.
    short = [r for r in board[:2] if (r.get("epochs_done") or 0) <= 15]
    if gap < 0.01 and short:
        rep.findings.append(
            Finding(
                "caution",
                "The top two are within noise of each other",
                f"The {gap:.4f} gap is small and these runs are short "
                f"({', '.join(str(r['epochs_done']) for r in board[:2])} epochs). "
                "Re-run with more epochs, or a second seed, before preferring one.",
            )
        )


def _efficiency(rep: Report) -> None:
    board = [r for r in rep.leaderboard if r.get("map_per_gflop")]
    if len(board) < 2:
        return
    best_acc = rep.leaderboard[0]
    best_eff = max(board, key=lambda r: r["map_per_gflop"])
    if best_eff["run_id"] == best_acc["run_id"]:
        rep.findings.append(
            Finding(
                "finding",
                f"{best_acc['name']} is both the most accurate and the most efficient",
                f"{best_acc['map_per_gflop']:.4f} mAP50-95 per GFLOP at "
                f"{best_acc['gflops']} GFLOPs. No trade-off to make here.",
            )
        )
        return

    acc_gain = best_acc["map50_95"] - best_eff["map50_95"]
    cost = best_acc["gflops"] / best_eff["gflops"] if best_eff["gflops"] else None
    rep.findings.append(
        Finding(
            "finding",
            f"{best_acc['name']} is more accurate, {best_eff['name']} is better value",
            f"{best_acc['name']} adds {acc_gain:+.4f} mAP50-95"
            + (f" for {cost:.1f}x the compute" if cost else "")
            + f" ({best_acc['gflops']} vs {best_eff['gflops']} GFLOPs). "
            "With one GPU slice shared across the queue, the cheaper model is "
            "often the better default.",
        )
    )


def _names(rows: list[dict[str, Any]], limit: int = 6) -> str:
    names = [r["name"] for r in rows]
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _convergence_findings(rep: Report) -> None:
    """One finding per verdict, not per run: eleven copies of the same
    sentence bury the one that differs."""
    improving, regressed = [], []
    for row in rep.leaderboard:
        c = rep.convergence.get(row["run_id"])
        if not c or c.verdict in ("unknown", "too_short"):
            continue
        if c.verdict == "still_improving":
            improving.append((row, c))
        elif c.verdict == "overfitting":
            regressed.append((row, c))
    if len(improving) == 1:
        row, c = improving[0]
        rep.findings.append(Finding(
            "finding", f"{row['name']} had not finished learning",
            f"{c.detail}. Its {row['map50_95']:.4f} is a floor, not a ceiling.",
        ))
    elif improving:
        rows = [r for r, _ in improving]
        gains = [float(m.group(1)) for _, c in improving
                 if (m := re.search(r"gained \+([0-9.]+)", c.detail or ""))]
        spread = (f" They gained +{min(gains):.4f} to +{max(gains):.4f} mAP50-95 over their last epochs."
                  if gains else "")
        rep.findings.append(Finding(
            "finding", f"{len(rows)} runs had not finished learning",
            f"{_names(rows)} peaked at or near their last epoch, so more epochs would likely raise "
            f"their scores.{spread} Treat their numbers as floors, not ceilings.",
        ))
    for row, c in regressed:
        rep.findings.append(Finding("finding", f"{row['name']} peaked then regressed", c.detail + "."))


def _ranking_confounded(rep: Report) -> None:
    """Warn when under-training makes the ranking provisional.

    If every run stopped while still improving, the order reflects how fast
    each model learns in the epochs allowed, not which one is better. Larger
    models converge more slowly, so this systematically favours small ones.
    """
    board = rep.leaderboard
    if len(board) < 2:
        return
    improving = [
        r for r in board
        if (rep.convergence.get(r["run_id"]) or tools.Convergence(r["run_id"])).verdict
        == "still_improving"
    ]
    if len(improving) < len(board):
        return

    gains = {
        r["run_id"]: (rep.convergence[r["run_id"]].tail_gain or 0.0) for r in board
    }
    steepest = max(board, key=lambda r: gains[r["run_id"]])
    leader = board[0]
    detail = (
        "Every experiment stopped while still gaining, so this order shows which model "
        "learns fastest in "
        f"{leader['epochs_done']} epochs — not which is better."
    )
    if steepest["run_id"] != leader["run_id"]:
        detail += (
            f" {steepest['name']} is climbing fastest "
            f"({gains[steepest['run_id']]:+.4f} over its final epochs versus "
            f"{gains[leader['run_id']]:+.4f} for {leader['name']}) and may overtake it "
            "with a longer budget — larger models converge more slowly."
        )
    rep.findings.append(
        Finding("caution", "The ranking is provisional: nothing has converged", detail)
    )


def _per_class(rep: Report) -> None:
    if not rep.leaderboard:
        return
    best = rep.leaderboard[0]
    rows = [c for c in tools.per_class_ap(best["run_id"]) if c.get("map50_95") is not None]
    if len(rows) < 2:
        return
    rows.sort(key=lambda c: c["map50_95"])
    weakest, strongest = rows[0], rows[-1]
    spread = strongest["map50_95"] - weakest["map50_95"]
    if spread < 0.05:
        rep.findings.append(
            Finding(
                "finding",
                "Performance is even across classes",
                f"All {len(rows)} classes fall within {spread:.3f} mAP50-95 of each other "
                f"in {best['name']} — no single class is dragging the average.",
            )
        )
        return

    detail = (
        f"In {best['name']}: {weakest['class']} at {weakest['map50_95']:.4f} versus "
        f"{strongest['class']} at {strongest['map50_95']:.4f} (spread {spread:.3f})."
    )
    # Cross-reference instance counts, or a low AP gets blamed on the model.
    wi, si = weakest.get("instances"), strongest.get("instances")
    if wi and si:
        if wi < si * 0.6:
            detail += (
                f" {weakest['class']} also has the fewer examples ({wi} vs {si}), "
                "so this looks like a data problem rather than a model one."
            )
        else:
            detail += (
                f" {weakest['class']} has comparable examples ({wi} vs {si}), so the gap "
                "is not simply a shortage of data — it is genuinely the harder class."
            )
    rep.findings.append(
        Finding("finding", f"{weakest['class']} is the weakest class", detail)
    )


def _dataset_cautions(rep: Report) -> None:
    d = rep.dataset
    if not d:
        return
    if d.get("placeholder_names"):
        rep.findings.append(
            Finding(
                "caution",
                "Class names are placeholders",
                "This archive shipped no data.yaml, so classes are named class_0..N. "
                "Per-class results are correct but unreadable until real names are set "
                f"in {d.get('url', 'the dataset')}'s data.yaml.",
            )
        )
    ratio = d.get("imbalance_ratio")
    if ratio and ratio >= 3:
        rep.findings.append(
            Finding(
                "caution",
                f"Classes are imbalanced {ratio}x",
                "The most common class has that many more boxes than the rarest, so "
                "overall mAP is dominated by the frequent classes. Read per-class AP "
                "rather than the headline number.",
            )
        )
    if d.get("missing_labels"):
        rep.findings.append(
            Finding(
                "caution",
                f"{d['missing_labels']} images have no label file",
                "Ultralytics treats these as backgrounds. If that is unintended, the "
                "labels are missing rather than empty.",
            )
        )
    share = d.get("box_size_share") or {}
    small = share.get("small_lt_1pct")
    if small and small > 0.3:
        rep.findings.append(
            Finding(
                "caution",
                f"{small * 100:.0f}% of boxes are small objects",
                "Below 1% of image area. Small objects respond strongly to higher imgsz "
                "and poorly to aggressive mosaic.",
            )
        )
    tr, va = d.get("train_images"), d.get("val_images")
    if tr and tr < 200:
        rep.findings.append(
            Finding(
                "caution",
                f"Only {tr} training images",
                "Differences between models at this size are easily noise; prefer "
                "repeated seeds over single runs.",
            )
        )
    if va and va < 50:
        rep.findings.append(
            Finding(
                "caution",
                f"Only {va} validation images",
                "mAP computed on this few images has wide error bars.",
            )
        )


def _failures(rep: Report) -> None:
    """Failed runs grouped by cause, in the words the study page uses."""
    from automl.core.failures import classify, summarise

    groups: dict[str, dict[str, Any]] = {}
    for f in rep.state.get("failures", []):
        d = classify(f["error"])
        key = d.kind if d else (summarise(f["error"]) or "unknown")
        g = groups.setdefault(key, {"message": d.message if d else (summarise(f["error"]) or "no error recorded"),
                                    "hint": d.hint if d else None, "rows": []})
        g["rows"].append(f)
    for g in sorted(groups.values(), key=lambda g: -len(g["rows"])):
        n = len(g["rows"])
        title = f"{g['rows'][0]['name']} failed" if n == 1 else f"{n} runs failed"
        detail = f"{g['message']}." + (f" {g['hint']}" if g["hint"] else "")
        if n > 1:
            detail += f" Runs: {_names(g['rows'])}."
        rep.findings.append(Finding("caution", title, detail))


def _next_steps(rep: Report) -> None:
    """Concrete experiments to queue next, each tied to a finding above."""
    board = rep.leaderboard
    d = rep.dataset
    steps: list[str] = []

    if not board:
        return

    best = board[0]
    c = rep.convergence.get(best["run_id"])
    if c and c.verdict == "still_improving":
        suggested = max(2 * (best["epochs_done"] or 1), 50)
        steps.append(
            f"Re-run {best['model']} at epochs={suggested} — {best['name']} was still "
            "improving when it stopped."
        )
    if c and c.verdict == "overfitting":
        steps.append(
            f"Re-run {best['model']} with patience set below {c.epochs_past_best} epochs, "
            "or raise augmentation (mosaic, mixup), to stop before it regresses."
        )
    all_improving = len(board) > 1 and all(
        (rep.convergence.get(r["run_id"]) or tools.Convergence(r["run_id"])).verdict
        == "still_improving"
        for r in board
    )
    if all_improving:
        budget = max(4 * (best["epochs_done"] or 1), 50)
        steps.append(
            f"Re-run every model at epochs={budget} before comparing them — none converged, "
            "so the current order may not hold."
        )
    if len(board) == 1:
        steps.append(
            "Queue a second architecture against this dataset — one experiment cannot "
            "tell you whether the model choice mattered."
        )
    else:
        scales = {str(r["model"]) for r in board}
        if all("n." in m or "n.pt" in m for m in scales):
            steps.append(
                "All experiments so far use nano models. Try the small variant "
                "(e.g. yolo11s.pt) to see whether capacity is the limit."
            )
    share = (d.get("box_size_share") or {}).get("small_lt_1pct")
    if share and share > 0.3:
        steps.append("Try imgsz=960 and mosaic=0.5 — a third of the boxes are small objects.")
    ratio = d.get("imbalance_ratio")
    if ratio and ratio >= 3:
        steps.append(
            "Consider class weighting or oversampling the rare classes before reading "
            "too much into the headline mAP."
        )
    if d.get("placeholder_names"):
        steps.append("Set real class names in the dataset's data.yaml so per-class AP is readable.")

    for step in steps[:5]:
        rep.findings.append(Finding("next", step, ""))
