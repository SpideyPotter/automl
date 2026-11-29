"""Dataset format adapters. Downloads and training engines stay independent.

Implement ``detect(root)`` and ``convert(root, output)`` and call ``register``
to add another format. Converters produce portable YOLO detection datasets.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol

import yaml

from automl.datasets.validate import (
    SPLIT_ALIASES,
    DatasetError,
    ValidationResult,
    discover_splits,
    validate,
)


class DatasetAdapter(Protocol):
    name: str

    def detect(self, root: Path) -> bool: ...

    def convert(self, root: Path, output: Path) -> None: ...


_registry: dict[str, DatasetAdapter] = {}


def register(adapter: DatasetAdapter) -> None:
    if adapter.name in _registry:
        raise ValueError(f"adapter already registered: {adapter.name}")
    _registry[adapter.name] = adapter


def available_formats() -> tuple[str, ...]:
    return tuple(_registry)


def _split(path: Path) -> str | None:
    for split, aliases in SPLIT_ALIASES.items():
        if any(part.lower() in aliases for part in path.parts):
            return split
        if any(
            path.stem.lower() in (f"instances_{a}", f"instances_{a}2017", f"instances_{a}2014")
            for a in aliases
        ):
            return split
    return None


def _inside(root: Path, path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise DatasetError(f"missing image or image outside dataset: {path.name}")
    return path


def _box(cid: int, x: float, y: float, w: float, h: float, width: float, height: float) -> str:
    if not all(math.isfinite(v) for v in (x, y, w, h, width, height)):
        raise DatasetError("non-finite bounding box or image dimensions")
    if width <= 0 or height <= 0 or w <= 0 or h <= 0:
        raise DatasetError("image dimensions and bounding box sizes must be positive")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise DatasetError("bounding box extends outside image")
    return f"{cid} {(x + w / 2) / width:.10g} {(y + h / 2) / height:.10g} {w / width:.10g} {h / height:.10g}"


def _write(output: Path, split: str, index: int, image: Path, boxes: list[str]) -> None:
    images, labels = output / "images" / split, output / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, images / f"{index}{image.suffix.lower()}")
    (labels / f"{index}.txt").write_text("\n".join(boxes) + ("\n" if boxes else ""))


def _config(output: Path, names: list[str]) -> None:
    if not names:
        raise DatasetError("dataset contains no classes")
    splits = {s: f"images/{s}" for s in SPLIT_ALIASES if (output / "images" / s).is_dir()}
    (output / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": ".", **splits, "nc": len(names), "names": names},
            sort_keys=False,
        )
    )


class YoloAdapter:
    name = "yolo"

    def detect(self, root: Path) -> bool:
        return (
            any(root.rglob("data.yaml"))
            or any(root.rglob("data.yml"))
            or any(
                p.suffix == ".txt" and "labels" in p.relative_to(root).parts
                for p in root.rglob("*.txt")
            )
        )

    def convert(self, root: Path, output: Path) -> None:
        raise NotImplementedError("YOLO datasets are validated in place")


class CocoAdapter:
    name = "coco"

    def _documents(self, root: Path):
        for path in sorted(root.rglob("*.json")):
            try:
                doc = json.loads(path.read_text())
            except (ValueError, UnicodeError):
                continue
            if isinstance(doc, dict) and all(
                k in doc for k in ("images", "annotations", "categories")
            ):
                yield path, doc

    def detect(self, root: Path) -> bool:
        return next(self._documents(root), None) is not None

    def convert(self, root: Path, output: Path) -> None:
        docs = list(self._documents(root))
        categories = {}
        for _, doc in docs:
            for cat in doc["categories"]:
                cid, name = cat["id"], str(cat["name"])
                if cid in categories and categories[cid] != name:
                    raise DatasetError(f"conflicting COCO category {cid}")
                categories[cid] = name
        ids = {cid: i for i, cid in enumerate(sorted(categories))}
        counters = {}
        for path, doc in docs:
            split = _split(path.relative_to(root))
            if split is None:
                raise DatasetError(
                    f"cannot determine COCO split for {path.name}; use train/val folders"
                )
            annotations = {}
            for ann in doc["annotations"]:
                if ann.get("iscrowd", 0):
                    raise DatasetError(
                        "COCO crowd annotations are unsupported; export ordinary detection boxes"
                    )
                annotations.setdefault(ann["image_id"], []).append(ann)
            image_ids = {im["id"] for im in doc["images"]}
            if len(image_ids) != len(doc["images"]) or set(annotations) - image_ids:
                raise DatasetError(
                    "duplicate COCO image ids or annotations referencing missing images"
                )
            for image in doc["images"]:
                filename = Path(image["file_name"])
                candidates = [path.parent / filename, root / filename, root / "images" / filename]
                candidates.extend(d / filename for d in discover_splits(root).values())
                # Standard COCO exports use train2017/ and val2017/.
                candidates.extend(root / f"{split}{year}" / filename for year in (2014, 2017))
                candidates.extend(
                    root / "images" / f"{split}{year}" / filename for year in (2014, 2017)
                )
                source = next((p for p in candidates if p.is_file()), candidates[0])
                boxes = []
                for ann in annotations.get(image["id"], []):
                    if ann["category_id"] not in ids:
                        raise DatasetError("COCO annotation references an unknown category")
                    boxes.append(
                        _box(
                            ids[ann["category_id"]],
                            *map(float, ann["bbox"]),
                            float(image["width"]),
                            float(image["height"]),
                        )
                    )
                index = counters.get(split, 0)
                counters[split] = index + 1
                _write(output, split, index, _inside(root, source), boxes)
        _config(output, [categories[cid] for cid in sorted(categories)])


class VocAdapter:
    name = "voc"

    def detect(self, root: Path) -> bool:
        return any(root.rglob("Annotations/*.xml"))

    def convert(self, root: Path, output: Path) -> None:
        records = []
        for path in sorted(root.rglob("Annotations/*.xml")):
            doc = ET.parse(path).getroot()
            base = path.parent.parent
            split = _split(path.relative_to(root))
            if split is None:
                memberships = []
                for canonical, aliases in SPLIT_ALIASES.items():
                    for alias in aliases:
                        manifest = base / "ImageSets" / "Main" / f"{alias}.txt"
                        if manifest.is_file() and path.stem in manifest.read_text().split():
                            memberships.append(canonical)
                if len(set(memberships)) != 1:
                    raise DatasetError(
                        f"VOC image {path.stem} needs exactly one train/val/test split"
                    )
                split = memberships[0]
            filename = doc.findtext("filename")
            if not filename:
                raise DatasetError(f"VOC annotation {path.name} has no filename")
            records.append((split, base, doc, filename))
        names = sorted(
            {obj.findtext("name") for _, _, doc, _ in records for obj in doc.findall("object")}
        )
        for index, (split, base, doc, filename) in enumerate(records):
            width, height = float(doc.findtext("size/width")), float(doc.findtext("size/height"))
            boxes = []
            for obj in doc.findall("object"):
                xmin, ymin, xmax, ymax = (
                    float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")
                )
                # VOC coordinates are one-based, inclusive.
                boxes.append(
                    _box(
                        names.index(obj.findtext("name")),
                        xmin - 1,
                        ymin - 1,
                        xmax - xmin + 1,
                        ymax - ymin + 1,
                        width,
                        height,
                    )
                )
            _write(output, split, index, _inside(root, base / "JPEGImages" / filename), boxes)
        _config(output, names)


def prepare(root: Path, format: str = "auto") -> ValidationResult:
    """Detect, convert, and validate a dataset before it reaches the trainer.

    Source annotations are preserved. Conversion is published only after validation.
    """
    root = root.resolve()
    if not root.is_dir():
        raise DatasetError(f"{root} is not a directory")
    if format == "auto":
        matches = [a for a in _registry.values() if a.detect(root)]
        if len(matches) != 1:
            raise DatasetError(f"expected one dataset format; detected {[a.name for a in matches]}")
        adapter = matches[0]
    else:
        if format not in _registry:
            raise DatasetError(f"unknown dataset format {format!r}; choose {available_formats()}")
        adapter = _registry[format]
    if adapter.name == "yolo":
        result = validate(root)
    else:
        # A sibling keeps converted files out of future source-format detection.
        destination = root.with_name(root.name + ".yolo")
        if not destination.exists():
            with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as tmp:
                staging = Path(tmp) / "dataset"
                staging.mkdir()
                try:
                    adapter.convert(root, staging)
                    validate(staging)
                except (ValueError, KeyError, TypeError, ET.ParseError) as exc:
                    raise DatasetError(f"invalid {adapter.name} dataset: {exc}") from exc
                staging.rename(destination)
        result = validate(destination)
    result.stats["adapter"] = {"source_format": adapter.name, "training_format": "yolo"}
    return result


from automl.datasets.adapters.hf_parquet import HfParquetAdapter

for _adapter in (YoloAdapter(), CocoAdapter(), VocAdapter(), HfParquetAdapter()):
    register(_adapter)
