"""Explicit validation repairs on a copy; source datasets remain unchanged."""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path

import yaml

from automl.datasets.validate import (
    IMAGE_EXTS,
    SPLIT_ALIASES,
    DatasetError,
    _guess_split,
    _label_for,
    _resolve_split,
    find_data_yaml,
    validate,
)


def missing_validation_options(root: Path) -> dict | None:
    root = root.resolve()
    try:
        data_yaml = find_data_yaml(root)
        cfg = yaml.safe_load(data_yaml.read_text())
        if not isinstance(cfg, dict):
            return None
        cfg_root = data_yaml.parent
        candidate = (cfg_root / str(cfg.get("path", "."))).resolve()
        if candidate.is_dir():
            cfg_root = candidate
        splits = {}
        for split, aliases in SPLIT_ALIASES.items():
            declared = next((cfg[a] for a in aliases if isinstance(cfg.get(a), str)), None)
            directory = _resolve_split(root, cfg_root, declared) or _guess_split(root, split)
            if directory:
                directory = directory.resolve()
                directory.relative_to(root)
                images = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
                if images:
                    splits[split] = (directory, images)
        if "val" in splits or "train" not in splits:
            return None
        train, images = splits["train"]
        test = splits.get("test")
        count = max(1, math.ceil(len(images) * .2))
        return {
            "train_count": len(images), "val_count": count,
            "remaining_train_count": len(images) - count,
            "test_count": len(test[1]) if test else 0,
            "can_split_train": len(images) >= 2,
            "can_use_test": bool(test) and not set(images).intersection(test[1]),
            "train_dir": str(train.relative_to(root)),
            "test_dir": str(test[0].relative_to(root)) if test else None,
        }
    except (DatasetError, OSError, ValueError, TypeError, yaml.YAMLError):
        return None


def repair_validation(source: Path, data_dir: Path, source_hash: str, strategy: str):
    if strategy not in ("split_train", "use_test"):
        raise ValueError("choose split_train or use_test")
    options = missing_validation_options(source)
    if not options or not options["can_split_train" if strategy == "split_train" else "can_use_test"]:
        raise ValueError("this dataset does not support the selected validation repair")
    revision = hashlib.sha256(f"{source_hash}:validation-v1:{strategy}:42".encode()).hexdigest()[:16]
    target = data_dir / revision
    if target.exists():
        return revision, validate(target)
    with tempfile.TemporaryDirectory(prefix=".validation-repair-", dir=data_dir) as tmp:
        destination = Path(tmp) / "dataset"
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".cache", ".idts_fetched", ".automl_fetched"))
        cfg_path = find_data_yaml(destination)
        cfg = yaml.safe_load(cfg_path.read_text())
        train = destination / options["train_dir"]
        cfg.update(path=".", train=options["train_dir"])
        for alias in ("valid", "validation", "training", "testing"):
            cfg.pop(alias, None)
        manifest = {"strategy": strategy, "source_hash": source_hash, "seed": 42}
        if strategy == "split_train":
            images = sorted(p for p in train.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            random.Random(42).shuffle(images)
            selected = images[:options["val_count"]]
            split_root = train
            if options["test_dir"]:
                cfg["test"] = options["test_dir"]
            else:
                cfg.pop("test", None)
            manifest["note"] = "Random image split; related images may need a group-aware split."
        else:
            split_root = destination / options["test_dir"]
            selected = sorted(p for p in split_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            cfg.pop("test", None)
            manifest["note"] = "Original test split used for validation; no independent test split remains."
        validation = destination / "automl-validation" / "images"
        if validation.parent.exists():
            raise ValueError("reserved validation directory already exists")
        manifest["validation_images"] = [str(p.relative_to(destination)) for p in selected]
        for image in selected:
            relative = image.relative_to(split_root)
            output = validation / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            label = _label_for(image)
            if label and label.is_file():
                label_output = (validation.parent / "labels" / relative).with_suffix(".txt")
                label_output.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(label), label_output)
            shutil.move(str(image), output)
        cfg["val"] = "automl-validation/images"
        # Put the normalized config at the dataset root, including nested exports.
        (destination / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (destination / ".automl-validation-repair.json").write_text(json.dumps(manifest, indent=2))
        validate(destination)
        destination.rename(target)
    result = validate(target)
    return revision, result
