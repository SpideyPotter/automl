"""Hugging Face detection datasets stored as Parquet.

The common layout (``datasets`` library, RF100 mirrors, ``detection-datasets``)
is one or more ``<split>-*.parquet`` files with an ``image`` column holding
the encoded bytes and an ``objects`` column holding ``bbox`` and ``category``
lists. Class names live in the ClassLabel feature, either in the Parquet
schema metadata, ``dataset_info.json``, or the README's YAML header.

Boxes are usually COCO ``[x, y, w, h]`` in pixels, but some uploads use
``[x1, y1, x2, y2]`` or normalised values. The format is decided once per
dataset from the data, never per box, so one odd box can't flip a whole split.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import yaml

from automl.datasets.validate import SPLIT_ALIASES, DatasetError

IMAGE_MAGIC = {b"\xff\xd8\xff": ".jpg", b"\x89PNG": ".png", b"BM": ".bmp", b"RIFF": ".webp"}
BBOX_KEYS = ("bbox", "bboxes", "boxes")
CATEGORY_KEYS = ("category", "categories", "label", "labels", "category_id")


def _parquet_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.parquet") if not any(x.startswith(".") for x in p.parts))


def _split_of(path: Path, root: Path) -> str | None:
    """'train-00000-of-00001.parquet', 'data/validation/0.parquet', ...

    Only the part inside the dataset counts: a parent directory that happens
    to be called 'test' must not make every file a test split.
    """
    words = [w for part in path.relative_to(root).parts for w in re.split(r"[-_.]", part.lower())]
    for split, aliases in SPLIT_ALIASES.items():
        if any(w in aliases for w in words):
            return split
    return None


def _names_from_feature(feature: Any) -> list[str] | None:
    """Find a ClassLabel's names anywhere inside a features description."""
    if isinstance(feature, dict):
        label = feature.get("class_label") or (feature if feature.get("_type") == "ClassLabel" else None)
        if isinstance(label, dict) and label.get("names"):
            names = label["names"]
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
            return [str(n) for n in names]
        for value in feature.values():
            found = _names_from_feature(value)
            if found:
                return found
    elif isinstance(feature, list):
        for value in feature:
            found = _names_from_feature(value)
            if found:
                return found
    return None


def _class_names(root: Path, files: list[Path]) -> list[str] | None:
    import pyarrow.parquet as pq

    meta = pq.read_schema(files[0]).metadata or {}
    if b"huggingface" in meta:
        found = _names_from_feature(json.loads(meta[b"huggingface"]).get("info", {}).get("features"))
        if found:
            return found
    for info in root.rglob("dataset_info.json"):
        found = _names_from_feature(json.loads(info.read_text()))
        if found:
            return found
    readme = root / "README.md"
    if readme.is_file():
        text = readme.read_text(errors="replace")
        if text.startswith("---"):
            header = text.split("---", 2)[1]
            try:
                found = _names_from_feature(yaml.safe_load(header))
            except yaml.YAMLError:
                found = None
            if found:
                return found
    return None


def _objects_column(schema) -> str | None:
    for name in ("objects", "annotations", "objects_list"):
        if name in schema.names:
            return name
    return None


def _image_bytes(cell: Any) -> bytes | None:
    if isinstance(cell, dict):
        return cell.get("bytes")
    if isinstance(cell, bytes | bytearray):
        return bytes(cell)
    return None


def _extension(data: bytes) -> str:
    for magic, ext in IMAGE_MAGIC.items():
        if data.startswith(magic):
            return ext
    return ".jpg"


def _pick(obj: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in obj and obj[key] is not None:
            return obj[key]
    return None


def _rows(files: list[Path], root: Path):
    import pyarrow.parquet as pq

    for path in files:
        split = _split_of(path, root)
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                yield split, row


def _box_format(samples: list[tuple[list[list[float]], float, float]]) -> str:
    """'xywh', 'xyxy' or 'norm_xywh', decided from up to a few hundred images."""
    boxes = [(b, w, h) for bs, w, h in samples for b in bs if len(b) == 4]
    if not boxes:
        return "xywh"
    if all(max(b) <= 1.0 for b, _, _ in boxes):
        return "norm_xywh"
    def fits(fmt):
        ok = 0
        for (a, b, c, d), w, h in boxes:
            if fmt == "xywh":
                ok += a + c <= w + 1 and b + d <= h + 1
            else:
                ok += c > a and d > b and c <= w + 1 and d <= h + 1
        return ok / len(boxes)
    xywh, xyxy = fits("xywh"), fits("xyxy")
    # xyxy boxes almost always also "fit" as xywh near the top-left, so
    # prefer xyxy only when it explains clearly more boxes.
    return "xyxy" if xyxy > xywh + 0.05 else "xywh"


def _to_yolo(cid: int, box: list[float], fmt: str, width: float, height: float) -> str | None:
    a, b, c, d = (float(v) for v in box)
    if fmt == "norm_xywh":
        a, b, c, d = a * width, b * height, c * width, d * height
    elif fmt == "xyxy":
        c, d = c - a, d - b
    # Clip to the image: exports often run a pixel over the edge.
    x1, y1 = max(0.0, a), max(0.0, b)
    x2, y2 = min(width, a + c), min(height, b + d)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    return f"{cid} {(x1 + w / 2) / width:.10g} {(y1 + h / 2) / height:.10g} {w / width:.10g} {h / height:.10g}"


class HfParquetAdapter:
    name = "hf-parquet"

    def detect(self, root: Path) -> bool:
        files = _parquet_files(root)
        if not files:
            return False
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return False
        schema = pq.read_schema(files[0])
        return "image" in schema.names and _objects_column(schema) is not None

    def convert(self, root: Path, output: Path) -> None:
        from PIL import Image

        files = _parquet_files(root)
        if not any(_split_of(f, root) for f in files):
            raise DatasetError("Parquet files need train/validation/test in their names")
        import pyarrow.parquet as pq

        column = _objects_column(pq.read_schema(files[0]))
        names = _class_names(root, files)

        def boxes_and_cats(row):
            objects = row.get(column) or {}
            if isinstance(objects, list):  # list of {bbox, category} structs
                bxs = [_pick(o, BBOX_KEYS) for o in objects]
                cats = [_pick(o, CATEGORY_KEYS) for o in objects]
            else:  # struct of parallel lists
                bxs = _pick(objects, BBOX_KEYS) or []
                cats = _pick(objects, CATEGORY_KEYS) or []
            return list(bxs), list(cats)

        def size(row, data):
            width, height = row.get("width"), row.get("height")
            if not width or not height:
                with Image.open(io.BytesIO(data)) as im:
                    width, height = im.size
            return float(width), float(height)

        # First pass over a sample to settle the box format.
        samples = []
        for split, row in _rows(files, root):
            data = _image_bytes(row.get("image"))
            if split is None or not data:
                continue
            bxs, _ = boxes_and_cats(row)
            samples.append((bxs, *size(row, data)))
            if len(samples) >= 300:
                break
        fmt = _box_format(samples)

        seen_ids: set[int] = set()
        counters: dict[str, int] = {}
        for split, row in _rows(files, root):
            data = _image_bytes(row.get("image"))
            if split is None or not data:
                continue
            width, height = size(row, data)
            bxs, cats = boxes_and_cats(row)
            lines = []
            for box, cat in zip(bxs, cats, strict=False):
                if box is None or cat is None or len(box) != 4:
                    continue
                cid = int(cat)
                line = _to_yolo(cid, box, fmt, width, height)
                if line:
                    lines.append(line)
                    seen_ids.add(cid)
            index = counters.get(split, 0)
            counters[split] = index + 1
            images, labels = output / "images" / split, output / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            (images / f"{index}{_extension(data)}").write_bytes(data)
            (labels / f"{index}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

        if not counters:
            raise DatasetError("no images found in the Parquet files")
        if names is None:
            if not seen_ids:
                raise DatasetError("dataset contains no boxes and no class names")
            names = [f"class_{i}" for i in range(max(seen_ids) + 1)]
        elif seen_ids and max(seen_ids) >= len(names):
            raise DatasetError(f"category id {max(seen_ids)} is beyond the {len(names)} class names")
        splits = {s: f"images/{s}" for s in SPLIT_ALIASES if (output / "images" / s).is_dir()}
        (output / "data.yaml").write_text(yaml.safe_dump(
            {"path": ".", **splits, "nc": len(names), "names": names, "hf_box_format": fmt},
            sort_keys=False,
        ))
