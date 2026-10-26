#!/usr/bin/env python3
"""A fake trainer for exercising the control plane without torch.

It is NOT a model. It honours exactly the same run-directory contract as
trainer/train.py - config.yaml in, train.log / events.jsonl / summary.json /
status.json out - so the scheduler, SSE streaming, leaderboard and UI can be
developed and tested on the login host while the real trainer runs in the pod.

Select it with AUTOML_TRAINER=stub.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import yaml


def main() -> int:
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    args = cfg.get("train_args", {})
    epochs = int(args.get("epochs", 5))
    delay = float(os.environ.get("AUTOML_STUB_EPOCH_SECONDS", "0.4"))
    fail_at = os.environ.get("AUTOML_STUB_FAIL_AT_EPOCH")
    started = time.time()

    (run_dir / "status.json").write_text(json.dumps({"state": "running", "pid": os.getpid()}))
    events = (run_dir / "events.jsonl").open("a", buffering=1)

    def emit(kind: str, **fields):
        events.write(json.dumps({"kind": kind, "ts": time.time(), **fields}) + "\n")
        events.flush()

    print(f"STUB trainer (no torch) | run_dir {run_dir}", flush=True)
    print(f"model={cfg.get('model')} epochs={epochs} batch={args.get('batch')}", flush=True)
    emit("env", stub=True)
    emit("start", model=cfg.get("model"), train_args=args)

    # Scale-dependent plateau so a leaderboard over several models is ordered
    # plausibly rather than randomly.
    seed = sum(ord(c) for c in str(cfg.get("model", "")))
    random.seed(seed)
    ceiling = 0.55 + (seed % 23) / 100.0
    best = {"map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0}
    best_epoch = 0

    try:
        for epoch in range(1, epochs + 1):
            time.sleep(delay)
            if fail_at and epoch == int(fail_at):
                raise RuntimeError(f"stub failure injected at epoch {epoch}")
            progress = 1.0 - math.exp(-3.0 * epoch / max(1, epochs))
            jitter = random.uniform(-0.012, 0.012)
            map50 = max(0.0, min(1.0, ceiling * progress + jitter))
            map5095 = max(0.0, map50 * 0.68)
            rec = {
                "epoch": epoch,
                "total_epochs": epochs,
                "losses": {
                    "box_loss": round(3.2 * math.exp(-2.0 * epoch / epochs) + 0.35, 4),
                    "cls_loss": round(2.6 * math.exp(-2.4 * epoch / epochs) + 0.22, 4),
                    "dfl_loss": round(1.9 * math.exp(-1.6 * epoch / epochs) + 0.85, 4),
                },
                "lr": {"pg0": round(0.01 * (1 - epoch / (epochs + 1)), 6)},
                "precision": round(max(0.0, map50 * 1.05 + jitter), 4),
                "recall": round(max(0.0, map50 * 0.93 - jitter), 4),
                "map50": round(map50, 4),
                "map50_95": round(map5095, 4),
            }
            emit("epoch", **rec)
            print(
                f"epoch {epoch}/{epochs} mAP50={rec['map50']:.4f} mAP50-95={rec['map50_95']:.4f}",
                flush=True,
            )
            if rec["map50_95"] > best["map50_95"]:
                best = {k: rec[k] for k in best}
                best_epoch = epoch

        emit("validating")
        time.sleep(delay)
        names = cfg.get("class_names") or ["class_0", "class_1"]
        summary = {
            "model": cfg.get("model"),
            "name": cfg.get("name", "train"),
            "stub": True,
            "pretrained": bool(cfg.get("pretrained", True)),
            "epochs_requested": epochs,
            "best_epoch": best_epoch,
            "train_seconds": round(time.time() - started, 2),
            "metrics": {k: round(v, 5) for k, v in best.items()},
            "params": 3_200_000 + (seed % 97) * 10_000,
            "gflops": round(8.7 + (seed % 31) / 10.0, 3),
            "per_class": [
                {
                    "class_id": i,
                    "class": n,
                    "map50": round(max(0.0, best["map50"] * random.uniform(0.6, 1.15)), 4),
                    "map50_95": round(max(0.0, best["map50_95"] * random.uniform(0.6, 1.15)), 4),
                }
                for i, n in enumerate(names)
            ],
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        emit("done", **summary["metrics"])
        (run_dir / "status.json").write_text(json.dumps({"state": "succeeded", "rc": 0}))
        print("stub summary.json written", flush=True)
        return 0

    except Exception as exc:
        print(f"stub error: {exc}", flush=True)
        emit("error", message=str(exc))
        (run_dir / "status.json").write_text(json.dumps({"state": "failed", "error": str(exc)}))
        return 1
    finally:
        events.close()


if __name__ == "__main__":
    sys.exit(main())
