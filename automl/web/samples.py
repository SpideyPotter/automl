"""A sample image with its boxes for each prepared dataset.

Studies and datasets are easier to tell apart by a picture of what they
contain than by a URL fragment, and the boxes show what the labels look
like. The first training image with a few boxes is picked, shrunk once to a
small JPEG next to the data, and its YOLO labels are read for the overlay.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from automl.core.config import get_settings
from automl.datasets.validate import IMAGE_EXTS, _label_for, discover_splits

log = logging.getLogger("automl.samples")

THUMB_WIDTH = 480
MAX_LOOK = 60  # images checked for a good sample before settling for any


def _train_dir(root: Path) -> Path | None:
    yml = root / "data.yaml"
    if yml.is_file():
        try:
            cfg = yaml.safe_load(yml.read_text()) or {}
        except yaml.YAMLError:
            cfg = {}
        base = root / str(cfg.get("path") or ".")
        train = cfg.get("train")
        for value in (train if isinstance(train, list) else [train]):
            if isinstance(value, str):
                for cand in (base / value, root / value):
                    if cand.is_dir():
                        return cand.resolve()
    return discover_splits(root).get("train")


def _boxes(label: Path, names: list[str]) -> list[dict[str, Any]]:
    out = []
    try:
        lines = label.read_text().splitlines()
    except OSError:
        return out
    for line in lines[:40]:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if w <= 0 or h <= 0:
            continue
        out.append({"x": max(0.0, cx - w / 2), "y": max(0.0, cy - h / 2), "w": min(1.0, w), "h": min(1.0, h),
                    "cls": cid, "label": names[cid] if 0 <= cid < len(names) else str(cid)})
    return out


def _pick(train: Path, names: list[str]) -> tuple[Path, list[dict[str, Any]]] | None:
    fallback = None
    for n, image in enumerate(sorted(p for p in train.rglob("*") if p.suffix.lower() in IMAGE_EXTS)):
        if n >= MAX_LOOK:
            break
        label = _label_for(image)
        boxes = _boxes(label, names) if label and label.is_file() else []
        # A few boxes shows the labels best; dozens turn into noise.
        if 2 <= len(boxes) <= 15:
            return image, boxes
        if fallback is None or (boxes and not fallback[1]):
            fallback = (image, boxes)
    return fallback


def _thumb_path(dataset_id: int) -> Path:
    return get_settings().data_dir / ".thumbs" / f"{dataset_id}.jpg"


@lru_cache(maxsize=256)
def _sample(dataset_id: int, path: str, names: tuple[str, ...]) -> dict[str, Any] | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    root = Path(path)
    train = _train_dir(root) if root.is_dir() else None
    if train is None:
        return None
    picked = _pick(train, list(names))
    if picked is None:
        return None
    image, boxes = picked
    out = _thumb_path(dataset_id)
    try:
        with Image.open(image) as im:
            width, height = im.size
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                im = im.convert("RGB")
                im.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 2))
                im.save(out, "JPEG", quality=82)
    except OSError as exc:
        log.warning("no sample for dataset %s: %s", dataset_id, exc)
        return None
    return {"image": f"/datasets/{dataset_id}/sample.jpg", "aspect": width / height if height else None,
            "boxes": boxes}


def sample(dataset: Any) -> dict[str, Any] | None:
    """The sample for a ready dataset, or None."""
    if dataset is None or getattr(dataset.status, "value", dataset.status) != "ready" or not dataset.path:
        return None
    args = (dataset.id, dataset.path, tuple(dataset.class_names or ()))
    result = _sample(*args)
    if result and not _thumb_path(dataset.id).exists():
        _sample.cache_clear()  # the thumbnail was cleaned up after it was cached: make it again
        result = _sample(*args)
    return result


def thumb_file(dataset_id: int) -> Path | None:
    p = _thumb_path(dataset_id)
    return p if p.is_file() else None
