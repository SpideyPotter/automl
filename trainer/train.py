#!/usr/bin/env python3
"""Train one experiment using the selected engine and a shared run contract."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import yaml

# Both direct script execution and Kubernetes use this entry point.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from automl.training import get_adapter
from automl.training.catalog import model_family, resolve_engine
from automl.training.events import EventWriter


def main() -> int:
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    events = EventWriter(run_dir / "events.jsonl")
    started = time.time()
    status_path = run_dir / "status.json"
    status_path.write_text(json.dumps({"state": "running", "pid": os.getpid()}))
    try:
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        if cfg.get("probe"):
            # Coding-agent API reference: fixed code, no training.
            from automl.training.probe import run_probe

            (run_dir / "probe.json").write_text(json.dumps(run_probe(cfg["probe"]), indent=2))
            status_path.write_text(json.dumps({"state": "succeeded", "rc": 0}))
            return 0
        engine = resolve_engine(cfg["model"], cfg.get("engine", "auto"))
        adapter = get_adapter(engine)
        if cfg.get("task", "object_detection") != adapter.task:
            raise ValueError(f"{engine} does not support task {cfg['task']!r}")
        print(f"AutoMl trainer | python {platform.python_version()} | engine {engine}", flush=True)
        import torch

        events.emit(
            "env",
            engine=engine,
            task=adapter.task,
            torch=torch.__version__,
            cuda=bool(torch.cuda.is_available()),
        )
        summary = adapter.train(cfg, run_dir, events)
        summary.update(
            engine=engine,
            task=adapter.task,
            family=cfg.get("family") or model_family(cfg["model"]),
            train_seconds=round(time.time() - started, 2),
        )
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        events.emit("done", **summary.get("metrics", {}))
        status_path.write_text(json.dumps({"state": "succeeded", "rc": 0}))
        return 0
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - terminal run failure boundary
        tb = traceback.format_exc()
        print(tb, flush=True)
        events.emit("error", message=str(exc))
        status_path.write_text(
            json.dumps({"state": "failed", "rc": 1, "error": str(exc), "traceback": tb})
        )
        return 1
    finally:
        events.close()


if __name__ == "__main__":
    sys.exit(main())
