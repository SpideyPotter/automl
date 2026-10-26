"""Validate that a downloaded directory really is a YOLO detection dataset,
and compute the stats v2 will reason over.

Datasets from Roboflow, Kaggle and random zips disagree about layout: the
data.yaml may be nested, missing, or point at paths that don't exist. Catching
that here is the difference between a clear error and a GPU-hour wasted on a
crash three minutes into training.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")

# Exports disagree on what the validation split is called. Roboflow writes
# 'valid/', the Ultralytics docs use 'val/'.
SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation"),
    "test": ("test", "testing"),
}


class DatasetError(ValueError):
    """The directory is not a usable YOLO dataset."""


@dataclass
class ValidationResult:
    data_yaml: Path
    root: Path
    class_names: list[str]
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def discover_splits(root: Path) -> dict[str, Path]:
    """Find split image directories by convention, without a data.yaml."""
    found: dict[str, Path] = {}
    for split in SPLITS:
        guess = _guess_split(root, split)
        if guess is not None:
            found[split] = guess
    return found


def synthesize_data_yaml(root: Path) -> tuple[Path, list[str]]:
    """Write a data.yaml for an archive that shipped without one.

    Plenty of real datasets (coco8, many Kaggle exports) ship only images/ and
    labels/; the config lives elsewhere. If the layout is conventional we can
    reconstruct it, inferring nc from the labels.
    """
    splits = discover_splits(root)
    if "train" not in splits or "val" not in splits:
        raise DatasetError(
            "no data.yaml, and could not infer the layout: expected images/train and "
            f"images/val (or train/images and val/images) under {root}. Found: "
            f"{sorted(p.name for p in root.iterdir()) [:12]}"
        )

    # Class ids in YOLO labels are absolute indices, so nc is max_id + 1 - not
    # the number of distinct ids present, which would shift every label.
    max_id = -1
    for sdir in splits.values():
        for img in sdir.rglob("*"):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = _label_for(img)
            if lbl is None or not lbl.exists():
                continue
            try:
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if parts:
                        max_id = max(max_id, int(float(parts[0])))
            except (OSError, ValueError):
                continue
    if max_id < 0:
        raise DatasetError(f"no data.yaml and no readable labels found under {root}")

    names = [f"class_{i}" for i in range(max_id + 1)]
    # 'path: .' keeps the dataset portable: the host sees it under data/<hash>
    # and the pod sees it under <mount>/data/<hash>. An absolute path here
    # would be a host path that does not exist inside the pod.
    cfg: dict[str, Any] = {"path": "."}
    for split, sdir in splits.items():
        cfg[split] = str(sdir.relative_to(root))
    cfg["nc"] = len(names)
    cfg["names"] = {i: n for i, n in enumerate(names)}

    out = root / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    warning = (
        f"no data.yaml in the archive; generated one with {len(names)} placeholder class "
        f"names (class_0..class_{max_id}) inferred from the labels. Edit "
        f"{out} to set real names."
    )
    return out, [warning]


def find_data_yaml(root: Path) -> Path:
    """Locate data.yaml, tolerating the extra wrapper directory that zips add."""
    candidates = [root / "data.yaml", root / "data.yml"]
    for c in candidates:
        if c.exists():
            return c
    # Shallow search first: a nested 'runs' or 'weights' dir can contain yamls
    # we must not pick up, so prefer the shallowest match.
    found = sorted(
        (p for p in root.rglob("*.y*ml") if p.name in ("data.yaml", "data.yml")),
        key=lambda p: len(p.relative_to(root).parts),
    )
    if found:
        return found[0]
    raise DatasetError(
        "no data.yaml found. A YOLO dataset needs a data.yaml listing nc/names and split paths."
    )


def _within(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _images_dir(path: Path) -> Path | None:
    """Accept a split given as either the images dir or its parent."""
    if path.is_dir():
        if any(p.suffix.lower() in IMAGE_EXTS for p in path.iterdir() if p.is_file()):
            return path
        sub = path / "images"
        if sub.is_dir():
            return sub
        return path
    return None


def _resolve_split(root: Path, cfg_root: Path, value: Any) -> Path | None:
    """Map a data.yaml split entry to a real image directory inside the dataset.

    Roboflow writes 'val: ../valid/images', which is relative to a directory
    one level below where the yaml actually sits - so resolving it literally
    lands outside the dataset. Anything that escapes the root is re-anchored by
    dropping the leading '..' segments.
    """
    if not value or not isinstance(value, str):
        return None

    raw = Path(value)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append((cfg_root / raw).resolve())
        candidates.append((root / raw).resolve())
        stripped = Path(*[part for part in raw.parts if part not in ("..", ".")])
        if stripped.parts:
            candidates.append((root / stripped).resolve())
            candidates.append((cfg_root / stripped).resolve())

    for cand in candidates:
        if not cand.is_dir():
            continue
        # Never accept a path outside the dataset: it would be unreachable from
        # the pod even if it happens to exist on the host.
        if not raw.is_absolute() and not _within(root, cand):
            continue
        found = _images_dir(cand)
        if found is not None:
            return found
    return None


def _guess_split(root: Path, split: str) -> Path | None:
    """Find a split by convention when data.yaml does not say, or is wrong."""
    for alias in SPLIT_ALIASES[split]:
        for guess in (root / "images" / alias, root / alias / "images", root / alias):
            if guess.is_dir():
                found = _images_dir(guess)
                if found is not None and any(
                    p.suffix.lower() in IMAGE_EXTS for p in found.rglob("*")
                ):
                    return found.resolve()
    return None


def _label_for(image: Path) -> Path | None:
    """YOLO pairs images/x.jpg with labels/x.txt by replacing the dir component."""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def validate(root: Path, *, sample_limit: int = 4000) -> ValidationResult:
    root = root.resolve()
    if not root.is_dir():
        raise DatasetError(f"{root} is not a directory")

    synth_warnings: list[str] = []
    try:
        data_yaml = find_data_yaml(root)
    except DatasetError:
        data_yaml, synth_warnings = synthesize_data_yaml(root)

    try:
        cfg = yaml.safe_load(data_yaml.read_text()) or {}
    except yaml.YAMLError as exc:
        raise DatasetError(f"data.yaml is not valid YAML: {exc}") from exc
    if not isinstance(cfg, dict):
        raise DatasetError("data.yaml must be a mapping")

    names = cfg.get("names")
    if isinstance(names, dict):
        class_names = [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    elif isinstance(names, list):
        class_names = [str(n) for n in names]
    else:
        raise DatasetError("data.yaml has no usable 'names' (expected a list or an index map)")

    warnings: list[str] = list(synth_warnings)
    nc = cfg.get("nc")
    if nc is not None and int(nc) != len(class_names):
        warnings.append(f"data.yaml nc={nc} disagrees with {len(class_names)} names; using names")

    cfg_root = data_yaml.parent
    if cfg.get("path"):
        maybe = Path(str(cfg["path"]))
        resolved = maybe if maybe.is_absolute() else (cfg_root / maybe)
        if resolved.is_dir():
            cfg_root = resolved.resolve()

    split_dirs: dict[str, Path] = {}
    for split in SPLITS:
        declared = next(
            (cfg[a] for a in SPLIT_ALIASES[split] if isinstance(cfg.get(a), str)), None
        )
        found = _resolve_split(root, cfg_root, declared)
        if found is None:
            found = _guess_split(root, split)
            if found is not None and declared:
                warnings.append(
                    f"data.yaml '{split}' points at {declared!r}, which does not resolve; "
                    f"using {found.relative_to(root)} instead"
                )
            elif found is not None and split in ("train", "val"):
                warnings.append(f"data.yaml has no '{split}'; using {found.relative_to(root)}")
        if found is not None:
            split_dirs[split] = found

    if "train" not in split_dirs:
        raise DatasetError("could not locate a train image directory")
    if "val" not in split_dirs:
        declared_val = next((cfg[a] for a in SPLIT_ALIASES["val"] if cfg.get(a)), None)
        available = ", ".join(split_dirs)
        raise DatasetError(
            "could not locate a val image directory (needed for mAP). "
            f"Declared validation path: {declared_val!r}. Found splits: {available}. "
            "Provide an export with validation images, or create a held-out split "
            "from the training data. The test split is not used automatically."
        )

    stats: dict[str, Any] = {"splits": {}, "class_counts": {}, "warnings": warnings}
    class_counter: collections.Counter[int] = collections.Counter()
    box_areas: list[float] = []
    total_boxes = 0

    for split, sdir in split_dirs.items():
        images = [p for p in sorted(sdir.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
        labelled = 0
        empty = 0
        missing = 0
        for img in images[:sample_limit]:
            lbl = _label_for(img)
            if lbl is None or not lbl.exists():
                missing += 1
                continue
            try:
                lines = [ln for ln in lbl.read_text().splitlines() if ln.strip()]
            except OSError:
                missing += 1
                continue
            if not lines:
                empty += 1
                continue
            labelled += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) < 5:
                    continue
                try:
                    cid = int(float(parts[0]))
                    w, h = float(parts[3]), float(parts[4])
                except ValueError:
                    continue
                class_counter[cid] += 1
                total_boxes += 1
                box_areas.append(w * h)
        stats["splits"][split] = {
            "images": len(images),
            "sampled": min(len(images), sample_limit),
            "labelled": labelled,
            "background_only": empty,
            "missing_labels": missing,
            "dir": str(sdir),
        }
        if images and missing == len(images[:sample_limit]):
            warnings.append(f"split '{split}': no label files found next to images")

    if not stats["splits"]["train"]["images"]:
        raise DatasetError(f"train directory {split_dirs['train']} contains no images")

    stats["class_counts"] = {
        (class_names[i] if i < len(class_names) else f"id_{i}"): n
        for i, n in sorted(class_counter.items())
    }
    stats["total_boxes"] = total_boxes
    if class_counter:
        counts = sorted(class_counter.values())
        stats["imbalance_ratio"] = round(counts[-1] / max(1, counts[0]), 2)
    if box_areas:
        # Small-object share drives imgsz and mosaic choices; v2 reasons over it.
        small = sum(1 for a in box_areas if a < 0.01)
        medium = sum(1 for a in box_areas if 0.01 <= a < 0.09)
        stats["box_size_share"] = {
            "small_lt_1pct": round(small / len(box_areas), 4),
            "medium_1_to_9pct": round(medium / len(box_areas), 4),
            "large_ge_9pct": round((len(box_areas) - small - medium) / len(box_areas), 4),
        }
        stats["mean_box_area_frac"] = round(sum(box_areas) / len(box_areas), 5)

    unknown = [i for i in class_counter if i >= len(class_names)]
    if unknown:
        warnings.append(f"labels reference class ids with no name: {sorted(unknown)[:10]}")

    # Rewrite data.yaml so it is portable: 'path: .' plus split paths relative
    # to the dataset root. Roboflow's '../valid/images' would otherwise break
    # inside the pod exactly as it broke here.
    normalised = {
        "path": ".",
        **{split: str(d.relative_to(root)) for split, d in split_dirs.items()},
        "nc": len(class_names),
        "names": {i: n for i, n in enumerate(class_names)},
    }
    original_splits = {s_: cfg.get(s_) for s_ in SPLITS if s_ in cfg}
    if any(
        original_splits.get(s_) != normalised.get(s_) for s_ in split_dirs
    ) or cfg.get("path") != ".":
        data_yaml.write_text(yaml.safe_dump(normalised, sort_keys=False))

    return ValidationResult(
        data_yaml=data_yaml, root=root, class_names=class_names, stats=stats, warnings=warnings
    )
