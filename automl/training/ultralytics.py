"""Ultralytics object detection training adapter."""

# Telemetry must tolerate differences between upstream versions.
# ruff: noqa: BLE001, S110
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from automl.training.catalog import model_family
from automl.training.events import EventWriter


def log(msg: str) -> None:
    print(msg, flush=True)


def resolve_data_yaml(data_yaml: Path) -> Path:
    """Rewrite a dataset's data.yaml so `path` is absolute.

    Ultralytics resolves relative paths against its own settings dir, not the
    yaml's location, so a dataset moved between host and pod breaks. Carried
    over from AgriLab, where this was a recurring failure.
    """
    cfg = yaml.safe_load(data_yaml.read_text())
    dataset_root = data_yaml.parent.resolve()
    path_value = cfg.get("path", ".")

    if path_value in {".", "./", ""}:
        cfg["path"] = str(dataset_root)
    elif not Path(path_value).is_absolute():
        cfg["path"] = str((dataset_root / path_value).resolve())

    # Re-anchor a path that does not exist where it claims to. Third-party
    # exports routinely hardcode the absolute path of whatever machine built
    # them, and a host path is meaningless inside the pod.
    declared = Path(cfg["path"])
    if not declared.is_dir():
        print(f"data.yaml path {declared} does not exist here; using {dataset_root}", flush=True)
        cfg["path"] = str(dataset_root)

    resolved = data_yaml.with_name(".data.resolved.yaml")
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return resolved


def make_epoch_callback(events: EventWriter, total_epochs: int):
    """Ultralytics on_fit_epoch_end hook.

    Metric keys differ across Ultralytics versions and model families, so read
    defensively: a KeyError here would kill a run that is otherwise fine.
    """
    # Ultralytics fires this hook once more after the training loop, repeating
    # the last epoch's numbers. Emitting it would report 5/4 epochs done and
    # push the UI progress bar past 100%.
    seen: set[int] = set()

    def on_fit_epoch_end(trainer) -> None:
        try:
            epoch_no = int(getattr(trainer, "epoch", -1)) + 1
            if epoch_no in seen or (total_epochs and epoch_no > total_epochs):
                return
            seen.add(epoch_no)
            metrics = dict(getattr(trainer, "metrics", {}) or {})

            def as_float(value) -> float | None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None

            # trainer.tloss is a dict keyed by loss name in Ultralytics 8.4
            # ({'box_loss': ..., 'cls_loss': ..., 'dfl_loss': ...}), but a
            # tensor in older releases. Handle both rather than assume.
            losses: dict[str, float] = {}
            tloss = getattr(trainer, "tloss", None)
            if isinstance(tloss, dict):
                for key, value in tloss.items():
                    f = as_float(value)
                    if f is not None:
                        losses[str(key)] = round(f, 5)
            elif tloss is not None:
                names = list(getattr(trainer, "loss_names", []) or [])
                values = tloss.tolist() if hasattr(tloss, "tolist") else tloss
                if not isinstance(values, (list, tuple)):
                    values = [values]
                for name, value in zip(names, values):
                    f = as_float(value)
                    if f is not None:
                        losses[str(name)] = round(f, 5)

            lr = {}
            for key, value in (getattr(trainer, "lr", {}) or {}).items():
                f = as_float(value)
                if f is not None:
                    # 8.4 reports 'lr/pg0'; strip the prefix for a stable key.
                    lr[str(key).split("/")[-1]] = f

            def pick(*keys: str) -> float | None:
                for k in keys:
                    if k in metrics:
                        f = as_float(metrics[k])
                        if f is not None:
                            return f
                return None

            events.emit(
                "epoch",
                epoch=epoch_no,
                total_epochs=total_epochs,
                losses=losses,
                lr=lr,
                precision=pick("metrics/precision(B)", "metrics/precision"),
                recall=pick("metrics/recall(B)", "metrics/recall"),
                map50=pick("metrics/mAP50(B)", "metrics/mAP50"),
                map50_95=pick("metrics/mAP50-95(B)", "metrics/mAP50-95"),
                fitness=pick("fitness"),
            )
        except Exception as exc:  # never let telemetry kill training
            events.emit("warning", message=f"epoch callback failed: {exc}")

    return on_fit_epoch_end


def read_results_csv(save_dir: Path) -> tuple[dict[str, float], int | None]:
    """Best row of Ultralytics' results.csv, by mAP50-95 then mAP50."""
    csv_path = save_dir / "results.csv"
    if not csv_path.exists():
        return {}, None
    import csv

    with csv_path.open() as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return {}, None

    def num(row: dict, key: str) -> float:
        val = row.get(key)
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    best = max(
        rows,
        key=lambda r: (num(r, "metrics/mAP50-95(B)"), num(r, "metrics/mAP50(B)")),
    )
    out = {}
    for key, name in (
        ("metrics/precision(B)", "precision"),
        ("metrics/recall(B)", "recall"),
        ("metrics/mAP50(B)", "map50"),
        ("metrics/mAP50-95(B)", "map50_95"),
    ):
        if key in best and best[key] not in (None, ""):
            out[name] = num(best, key)
    best_epoch = None
    if "epoch" in best:
        try:
            best_epoch = int(float(best["epoch"]))
        except (TypeError, ValueError):
            best_epoch = None
    return out, best_epoch


def model_complexity(model) -> dict[str, Any]:
    """Parameter count and GFLOPs, for the speed/accuracy column of the board."""
    info: dict[str, Any] = {}
    try:
        from ultralytics.utils.torch_utils import get_flops, get_num_params

        info["params"] = int(get_num_params(model.model))
        info["gflops"] = round(float(get_flops(model.model)), 3)
    except Exception:
        try:
            info["params"] = int(sum(p.numel() for p in model.model.parameters()))
        except Exception:
            pass
    try:
        info["layers"] = len(list(model.model.modules()))
    except Exception:
        pass
    return info


def per_class_metrics(val_results, class_names, events: EventWriter | None = None):
    """Per-class P/R/AP50/AP50-95, so a study can say which classes are weak.

    Never use `array or default` on these: ap_class_index and friends are numpy
    arrays, and bool() on a multi-element array raises ValueError. That is what
    silently emptied this table before.
    """
    rows: list[dict[str, Any]] = []
    try:
        box = val_results.box
        idx = getattr(box, "ap_class_index", None)
        if idx is None:
            return rows
        indices = [int(c) for c in list(idx)]

        def name_of(cid: int) -> str:
            if isinstance(class_names, dict):
                return str(class_names.get(cid, cid))
            if isinstance(class_names, (list, tuple)) and cid < len(class_names):
                return str(class_names[cid])
            return str(cid)

        # class_result(i) -> (p, r, ap50, ap) and is the documented accessor.
        use_class_result = hasattr(box, "class_result")
        for i, cid in enumerate(indices):
            row: dict[str, Any] = {"class_id": cid, "class": name_of(cid)}
            if use_class_result:
                try:
                    p_, r_, ap50_, ap_ = box.class_result(i)
                    row.update(
                        precision=round(float(p_), 5),
                        recall=round(float(r_), 5),
                        map50=round(float(ap50_), 5),
                        map50_95=round(float(ap_), 5),
                    )
                    rows.append(row)
                    continue
                except Exception:
                    pass
            for attr, key in (
                ("p", "precision"),
                ("r", "recall"),
                ("ap50", "map50"),
                ("ap", "map50_95"),
            ):
                seq = getattr(box, attr, None)
                if seq is not None and i < len(seq):
                    row[key] = round(float(seq[i]), 5)
            rows.append(row)

        # Instances per class gives the table its denominator: a weak class
        # with 12 boxes means something different from one with 800.
        counts = getattr(val_results, "nt_per_class", None)
        if counts is not None:
            for row in rows:
                cid = row["class_id"]
                if cid < len(counts):
                    row["instances"] = int(counts[cid])
    except Exception as exc:
        if events is not None:
            events.emit("warning", message=f"per-class metrics unavailable: {exc}")
    return rows


def build_model(cfg: dict[str, Any], events: EventWriter):
    from ultralytics import RTDETR, YOLO

    model_ref = cfg["model"]
    family = model_family(model_ref)
    pretrained = bool(cfg.get("pretrained", True))
    weights_dir = cfg.get("weights_dir")

    # Prefer a host-prefetched checkpoint: pods may not reach GitHub, and
    # Ultralytics would otherwise try to download on first use.
    if model_ref.endswith(".pt") and weights_dir:
        local = Path(weights_dir) / Path(model_ref).name
        if local.exists():
            log(f"using prefetched weights: {local}")
            model_ref = str(local)
        else:
            events.emit("warning", message=f"no prefetched weights at {local}; may download")

    if not pretrained:
        if not str(model_ref).endswith((".yaml", ".yml")):
            raise SystemExit(
                f"pretrained=false needs an architecture yaml, got {model_ref!r}. "
                "Use e.g. yolov8n.yaml, not a .pt checkpoint."
            )
        log(f"training from scratch (random init): {model_ref}")
    constructor = RTDETR if family == "rtdetr" else YOLO
    model = constructor(model_ref)
    if model.task != "detect":
        raise ValueError(
            f"only object_detection training is supported; model task is {model.task!r}"
        )
    return model


class UltralyticsAdapter:
    name = "ultralytics"
    task = "object_detection"

    def train(self, cfg, run_dir, events):
        return train(cfg, run_dir, events)


def train(cfg, run_dir, events):
    started = time.time()
    data_yaml = resolve_data_yaml(Path(cfg["data"]).resolve())
    train_kwargs: dict[str, Any] = dict(cfg.get("train_args", {}))
    total_epochs = int(train_kwargs.get("epochs", 100))

    model = build_model(cfg, events)
    model.add_callback("on_fit_epoch_end", make_epoch_callback(events, total_epochs))

    train_kwargs.update(
        data=str(data_yaml),
        project=str(run_dir / "ultralytics"),
        name=cfg.get("name", "train"),
        exist_ok=True,
        device=cfg.get("device", "0"),
    )
    if not cfg.get("pretrained", True):
        train_kwargs["pretrained"] = False

    events.emit("start", model=cfg["model"], train_args=train_kwargs)
    log(f"train kwargs: {json.dumps(train_kwargs, default=str)}")

    results = model.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    log(f"training done, artifacts: {save_dir}")

    # Final val pass for per-class metrics; the training loop only keeps aggregates.
    events.emit("validating")
    val = model.val(
        data=str(data_yaml),
        imgsz=train_kwargs.get("imgsz", 640),
        device=cfg.get("device", "0"),
        verbose=False,
        project=str(run_dir / "ultralytics"),
        name="val",
        exist_ok=True,
    )
    names = getattr(model.model, "names", {}) or {}
    per_class = per_class_metrics(val, names, events)

    best, best_epoch = read_results_csv(save_dir)
    summary: dict[str, Any] = {
        "model": cfg["model"],
        "name": cfg.get("name", "train"),
        "pretrained": bool(cfg.get("pretrained", True)),
        "epochs_requested": total_epochs,
        "best_epoch": best_epoch,
        "train_seconds": round(time.time() - started, 2),
        "save_dir": str(save_dir),
        "metrics": best,
        "per_class": per_class,
        **model_complexity(model),
    }
    try:
        box = val.box
        summary["metrics_final"] = {
            "map50": round(float(box.map50), 5),
            "map50_95": round(float(box.map), 5),
            "precision": round(float(box.mp), 5),
            "recall": round(float(box.mr), 5),
        }
        # results.csv can be missing on a very short run; fall back to val.
        if not best:
            summary["metrics"] = summary["metrics_final"]
    except Exception as exc:
        events.emit("warning", message=f"val summary failed: {exc}")

    summary.update(engine="ultralytics", task="object_detection", family=model_family(cfg["model"]))
    return summary
