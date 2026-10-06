from __future__ import annotations

import random
from pathlib import Path

import pytest


def make_yolo_dataset(
    root: Path,
    *,
    n_train: int = 12,
    n_val: int = 4,
    classes: list[str] | None = None,
    layout: str = "images_split",
    write_yaml: bool = True,
    imbalance: bool = False,
) -> Path:
    """Build a tiny valid YOLO dataset.

    layout mirrors the real-world variants we have to tolerate:
      images_split -> images/train, labels/train   (Ultralytics docs style)
      split_images -> train/images, train/labels
      roboflow     -> train/images + valid/images, data.yaml with '../' paths
    """
    classes = classes or ["leaf", "stem"]
    rng = random.Random(7)
    # A 1x1 PNG is enough: the validator reads labels, never pixels.
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000a49444154789c6300010000050001"
        "0d0a2db40000000049454e44ae426082"
    )
    # Roboflow names the validation split 'valid' and writes '../' paths.
    val_dir = "valid" if layout == "roboflow" else "val"
    for split, n in (("train", n_train), (val_dir, n_val)):
        if layout == "images_split":
            img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        else:
            img_dir, lbl_dir = root / split / "images", root / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (img_dir / f"im{i:03d}.png").write_bytes(png)
            rows = []
            # Skew class 0 heavily when testing imbalance detection.
            n_boxes = 1 if not imbalance else (3 if i % 2 == 0 else 1)
            for _ in range(n_boxes):
                cid = 0 if imbalance else rng.randrange(len(classes))
                w = rng.uniform(0.04, 0.4)
                h = rng.uniform(0.04, 0.4)
                rows.append(f"{cid} {rng.uniform(.2,.8):.4f} {rng.uniform(.2,.8):.4f} {w:.4f} {h:.4f}")
            (lbl_dir / f"im{i:03d}.txt").write_text("\n".join(rows) + "\n")

    if write_yaml:
        if layout == "images_split":
            body = "path: .\ntrain: images/train\nval: images/val\n"
        elif layout == "roboflow":
            # Exactly what Roboflow writes: no 'path', and '../' prefixes that
            # resolve outside the dataset root.
            body = "train: ../train/images\nval: ../valid/images\n"
        else:
            body = "path: .\ntrain: train/images\nval: val/images\n"
        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
        (root / "data.yaml").write_text(f"{body}nc: {len(classes)}\nnames:\n{names}\n")
    return root


@pytest.fixture
def dataset_factory(tmp_path):
    def _make(**kwargs):
        root = tmp_path / kwargs.pop("name", "ds")
        root.mkdir(parents=True, exist_ok=True)
        return make_yolo_dataset(root, **kwargs)

    return _make
