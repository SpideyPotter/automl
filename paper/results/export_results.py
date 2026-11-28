"""Export the paper's results from the AutoMl database and run directories.

Run inside the trainer pod after the study finishes:
    kubectl -n dgx-s-bmu-cse-230480-restricted exec automl-trainer -- \
        python /workspace/paper/results/export_results.py [--study 10]

Writes into this directory:
    runs.csv            one row per successful run
    summary.csv         mean and sample std per configuration
    curves.csv          per-epoch validation mAP50-95, mean and std per configuration
    results_table.tex   Table body: detection results (mean +- std), best in bold
    ablation_table.tex  Table body: YOLO11n pretrained vs. scratch
    overhead.txt        control-plane overhead (submission to running)
    map_curves.pdf      validation mAP50-95 per epoch, mean line with +- std band
Reported metrics are those of the best epoch on the validation split (the
checkpoint each engine keeps as best.pt); the final-epoch value is in runs.csv.
"""

import argparse
import csv
import json
import sqlite3
import statistics
from collections import OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# (model reference, pretrained) -> label, in table order
CONFIGS = OrderedDict([
    (("yolo11n.pt", 1), "YOLO11n"),
    (("yolov8n.pt", 1), "YOLOv8n"),
    (("rtdetr-l.pt", 1), "RT-DETR-L"),
    (("fasterrcnn_resnet50_fpn", 1), "Faster R-CNN R50-FPN"),
    (("yolo11n.yaml", 0), "YOLO11n (scratch)"),
])


def ts(value):
    return datetime.fromisoformat(value) if value else None


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    if len(values) == 1:
        return values[0], 0.0, 1
    return statistics.mean(values), statistics.stdev(values), len(values)


def fmt(m, s, digits=3, bold=False):
    if m is None:
        return "n/r"
    text = f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"
    return f"\\textbf{{{m:.{digits}f}}} $\\pm$ {s:.{digits}f}" if bold else text


def load_runs(study_id):
    db = sqlite3.connect(ROOT / "idts.db")
    rows = db.execute(
        "select id, model, config_json, submitted_at, started_at, finished_at "
        "from run where study_id=? and state='succeeded' order by id", (study_id,)
    ).fetchall()
    runs = []
    for run_id, model, config_json, submitted, started, finished in rows:
        config = json.loads(config_json or "{}")
        pretrained = 1 if config.get("pretrained", True) else 0
        if (model, pretrained) not in CONFIGS:
            continue
        run_dir = ROOT / "studies" / str(study_id) / "runs" / str(run_id)
        summary = json.loads((run_dir / "summary.json").read_text())
        epochs = []
        for line in (run_dir / "events.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event.get("kind") == "epoch":
                epochs.append((event["epoch"], event.get("map50_95")))
        best = summary.get("metrics", {})
        final = summary.get("metrics_final", {}) or {}
        overhead = None
        if ts(submitted) and ts(started):
            overhead = (ts(started) - ts(submitted)).total_seconds()
        runs.append({
            "run_id": run_id,
            "config": CONFIGS[(model, pretrained)],
            "model": model,
            "pretrained": pretrained,
            "seed": config.get("train_args", {}).get("seed"),
            "epochs": summary.get("epochs_requested"),
            "best_epoch": summary.get("best_epoch"),
            "map50": best.get("map50"),
            "map50_95": best.get("map50_95"),
            "precision": best.get("precision"),
            "recall": best.get("recall"),
            "final_map50_95": final.get("map50_95", epochs[-1][1] if epochs else None),
            "train_minutes": (summary.get("train_seconds") or 0) / 60 or None,
            "params_m": (summary.get("params") or 0) / 1e6 or None,
            "gflops": summary.get("gflops"),
            "submit_to_running_s": overhead,
            "_curve": epochs,
        })
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=int, default=10)
    study = parser.parse_args().study
    runs = load_runs(study)
    if not runs:
        raise SystemExit(f"no successful runs for study {study}")

    fields = [k for k in runs[0] if not k.startswith("_")]
    with (HERE / "runs.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({k: run[k] for k in fields})

    by_config = defaultdict(list)
    for run in runs:
        by_config[run["config"]].append(run)
    metrics = ["map50", "map50_95", "precision", "recall", "train_minutes"]
    summary = OrderedDict()
    for label in CONFIGS.values():
        group = by_config.get(label, [])
        if not group:
            continue
        summary[label] = {m: mean_std([r[m] for r in group]) for m in metrics}
        summary[label]["n"] = len(group)
        summary[label]["seeds"] = sorted(r["seed"] for r in group)
        summary[label]["params_m"] = group[0]["params_m"]
        summary[label]["gflops"] = group[0]["gflops"]

    with (HERE / "summary.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["config", "n", "seeds", "params_m", "gflops"]
                        + [f"{m}_{s}" for m in metrics for s in ("mean", "std")])
        for label, s in summary.items():
            writer.writerow([label, s["n"], " ".join(map(str, s["seeds"])), s["params_m"], s["gflops"]]
                            + [x for m in metrics for x in s[m][:2]])

    # Main results table: pretrained models only; the scratch model goes to the ablation.
    main_rows = [k for k in summary if k != "YOLO11n (scratch)"]
    best50 = max(main_rows, key=lambda k: summary[k]["map50"][0])
    best95 = max(main_rows, key=lambda k: summary[k]["map50_95"][0])
    fastest = min(main_rows, key=lambda k: summary[k]["train_minutes"][0])
    lines = []
    for label in main_rows:
        s = summary[label]
        params = f"{s['params_m']:.1f}" if s["params_m"] else "n/r"
        gflops = f"{s['gflops']:.1f}" if s["gflops"] else "n/r"
        lines.append(
            f"{label} & {params} & {gflops} & {fmt(*s['map50'][:2], bold=label == best50)} & "
            f"{fmt(*s['map50_95'][:2], bold=label == best95)} & "
            f"{fmt(*s['train_minutes'][:2], digits=1, bold=label == fastest)} \\\\"
        )
    (HERE / "results_table.tex").write_text(
        "% Model & Params (M) & GFLOPs & mAP50 & mAP50:95 & Train time (min); "
        "n = 3 seeds each, best mean in bold\n" + "\n".join(lines) + "\n")

    if "YOLO11n" in summary and "YOLO11n (scratch)" in summary:
        a, b = summary["YOLO11n"], summary["YOLO11n (scratch)"]
        rows = [
            f"YOLO11n, COCO-pretrained & {fmt(*a['map50'][:2], bold=True)} & {fmt(*a['map50_95'][:2], bold=True)} \\\\",
            f"YOLO11n, from scratch & {fmt(*b['map50'][:2])} & {fmt(*b['map50_95'][:2])} \\\\",
            "\\midrule",
            f"$\\Delta$ (scratch $-$ pretrained) & {b['map50'][0] - a['map50'][0]:+.3f} & "
            f"{b['map50_95'][0] - a['map50_95'][0]:+.3f} \\\\",
        ]
        (HERE / "ablation_table.tex").write_text(
            "% Variant & mAP50 & mAP50:95 (mean +- std over 3 seeds)\n" + "\n".join(rows) + "\n")

    overheads = [r["submit_to_running_s"] for r in runs if r["submit_to_running_s"] is not None]
    m, s, n = mean_std(overheads)
    (HERE / "overhead.txt").write_text(
        f"submission -> running (scheduler-observed), n={n}: mean {m:.2f} s, std {s:.2f} s, "
        f"min {min(overheads):.2f} s, max {max(overheads):.2f} s\n"
        "Granularity is bounded by the scheduler poll interval; it includes writing\n"
        "config.yaml, the pod exec, and the first status poll.\n")

    curves = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for epoch, value in run["_curve"]:
            if value is not None:
                curves[run["config"]][epoch].append(value)
    with (HERE / "curves.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["config", "epoch", "n", "map50_95_mean", "map50_95_std"])
        for label in summary:
            for epoch in sorted(curves[label]):
                cm, cs, cn = mean_std(curves[label][epoch])
                writer.writerow([label, epoch, cn, f"{cm:.5f}", f"{cs:.5f}"])

    plot(summary, curves)
    print((HERE / "results_table.tex").read_text())
    print((HERE / "ablation_table.tex").read_text() if (HERE / "ablation_table.tex").exists() else "")
    print((HERE / "overhead.txt").read_text())


def plot(summary, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "font.size": 9})
    styles = {
        "YOLO11n": ("#3b5b8c", "-"),
        "YOLOv8n": ("#7aa0d4", "--"),
        "RT-DETR-L": ("#3d7a4f", "-"),
        "Faster R-CNN R50-FPN": ("#8a6a2f", "-."),
        "YOLO11n (scratch)": ("#9b2c2c", ":"),
    }
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for label in summary:
        epochs = sorted(curves[label])
        if not epochs:
            continue
        means = [statistics.mean(curves[label][e]) for e in epochs]
        stds = [statistics.stdev(curves[label][e]) if len(curves[label][e]) > 1 else 0 for e in epochs]
        color, ls = styles.get(label, ("black", "-"))
        ax.plot(epochs, means, color=color, ls=ls, lw=1.4, label=label)
        ax.fill_between(epochs, [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)], color=color, alpha=0.18, lw=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Validation mAP$_{50:95}$")
    ax.set_xlim(1, max(max(curves[k]) for k in summary if curves[k]))
    ax.set_ylim(0, 1)
    ax.grid(True, lw=0.4, alpha=0.5)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "map_curves.pdf")
    fig.savefig(HERE / "map_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
