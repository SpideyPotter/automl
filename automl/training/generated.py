"""Detection models whose builder was written by the coding agent.

The registry is a JSON file, not a database table, because the trainer reads it
too and the trainer runs in a pod that has the shared mount but no database.
Only adapters a person approved are in it. The trainer refuses to import a
module whose bytes no longer match the hash recorded at approval or smoke-test
time, so editing a file on disk cannot slip unreviewed code into a run.

This module stays torch-free at import time; torch is imported inside train().
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

ENGINE = "generated"
FAMILY = "generated"
ADAPTER_DIR = "generated_adapters"
MODEL_ID = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
# Torchvision publishes checkpoints as <name>-<sha256 prefix>.pth, which is what
# lets the host verify a download without trusting the model's own claim.
WEIGHTS_URL = re.compile(r"^https://download\.pytorch\.org/models/([A-Za-z0-9_.]+-[0-9a-f]{8,}\.pth)$")


def root() -> Path:
    """The workspace root as this process sees it: host path or pod mount."""
    env = os.environ.get("AUTOML_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def registry_path() -> Path:
    return root() / ADAPTER_DIR / "registry.json"


def approved() -> dict[str, dict[str, Any]]:
    path = registry_path()
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def lookup(model: str) -> dict[str, Any] | None:
    return approved().get(model)


def register(model: str, entry: dict[str, Any]) -> None:
    """Atomically add one approved adapter."""
    data = approved()
    data[model] = entry
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        tmp = Path(fh.name)
    tmp.replace(path)


def weights_filename(url: str | None) -> str | None:
    if not url:
        return None
    match = WEIGHTS_URL.match(url)
    return match.group(1) if match else None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_config(entry: dict[str, Any]) -> dict[str, Any]:
    """The adapter reference a run's config.yaml carries to the trainer."""
    return {"path": entry["path"], "sha256": entry["sha256"], "weights": entry.get("weights")}


def load_module(adapter: dict[str, Any]):
    """Import a generated module after verifying it is the reviewed file."""
    rel = Path(adapter["path"])
    if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != (ADAPTER_DIR,):
        raise ValueError(f"generated adapter path must stay under {ADAPTER_DIR}/: {rel}")
    # "file" is the same path translated for the trainer (pod mount or host),
    # written by the scheduler; the hash check below is what makes it safe.
    path = Path(adapter["file"]) if adapter.get("file") else root() / rel
    data = path.read_bytes()
    if sha256_bytes(data) != adapter["sha256"]:
        raise ValueError(f"generated adapter {rel} changed since it was checked; refusing to run it")
    spec = importlib.util.spec_from_file_location(f"automl_generated_{adapter['sha256'][:12]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "build_model", None)):
        raise TypeError(f"{rel} does not define build_model")
    return module


class GeneratedAdapter:
    """Runs the shared Torchvision-style loop around a generated builder.

    The agent writes only the model. Data loading, optimisation, checkpoints
    and mAP evaluation are the same code the Torchvision engine uses, so a
    generated model's leaderboard numbers are comparable with the others.
    """

    name = ENGINE
    task = "object_detection"

    def train(self, cfg, run_dir, events):
        from automl.training.torchvision import train_detection

        adapter = cfg.get("adapter") or {}
        module = load_module(adapter)
        checkpoint = None
        if cfg.get("pretrained", True):
            if not adapter.get("weights"):
                raise ValueError("this generated adapter has no pretrained checkpoint; set pretrained=false")
            checkpoint = Path(cfg["weights_dir"]) / adapter["weights"]
            if not checkpoint.is_file():
                raise ValueError(f"prefetched checkpoint missing: {checkpoint}")

        def build(n_classes: int, imgsz: int):
            model = module.build_model(
                num_classes=n_classes + 1,
                imgsz=imgsz,
                checkpoint=str(checkpoint) if checkpoint else None,
            )
            import torch

            if not isinstance(model, torch.nn.Module):
                raise TypeError("build_model must return a torch.nn.Module")
            return model

        return train_detection(
            cfg,
            run_dir,
            events,
            engine=self.name,
            build=build,
            notes={"adapter": adapter["path"], "adapter_sha256": adapter["sha256"]},
            limits=cfg.get("smoke"),
        )
