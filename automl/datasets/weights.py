"""Prefetch COCO checkpoints on the host.

Pods may not reach GitHub, and Ultralytics downloads weights lazily on first
use - which would fail mid-run, after the GPU was already claimed.
"""

from __future__ import annotations

import difflib
import hashlib
import tempfile
from pathlib import Path

import httpx

from automl.core.config import get_settings
from automl.training.catalog import RTDETR_MODELS, TORCHVISION_MODELS


def ensure_torchvision(model: str) -> tuple[bool, str]:
    """Cache official detection weights on the host, verified by upstream hash."""
    return ensure_pytorch_checkpoint(TORCHVISION_MODELS[model])


def ensure_pytorch_checkpoint(filename: str) -> tuple[bool, str]:
    """Fetch download.pytorch.org/models/<name>-<sha256 prefix>.pth into weights/.

    The hash prefix in the published filename is checked, so a generated
    adapter naming the wrong file fails here rather than loading garbage.
    """
    destination = get_settings().weights_dir / filename
    expected = filename.rsplit("-", 1)[1].split(".")[0]

    def valid(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest().startswith(expected)

    if destination.is_file() and valid(destination):
        return True, f"cached {filename}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".checkpoint-") as tmp:
            temporary_path = Path(tmp) / filename
            with httpx.stream(
                "GET",
                f"https://download.pytorch.org/models/{filename}",
                follow_redirects=True,
                timeout=120,
            ) as response:
                response.raise_for_status()
                with temporary_path.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 20):
                        handle.write(chunk)
            if not valid(temporary_path):
                return False, f"checkpoint checksum mismatch: {filename}"
            temporary_path.replace(destination)
        return True, f"downloaded {filename}"
    except httpx.HTTPError as exc:
        return False, f"could not fetch checkpoint {filename}: {exc}"


BASE = "https://github.com/ultralytics/assets/releases/download"
RELEASE_TAGS = ("v8.3.0", "v8.4.0")

# Checkpoint names that actually exist upstream, used to suggest a correction
# for a typo. 'yolo8n.pt' is the classic one: the v is not optional.
KNOWN_MODELS = tuple(
    f"{family}{scale}.pt"
    for family in ("yolov5", "yolov8", "yolov9", "yolov10", "yolo11", "yolo12", "yolo26")
    for scale in ("n", "s", "m", "l", "x")
) + RTDETR_MODELS


def suggest(name: str) -> list[str]:
    """Closest real checkpoint names to a name that could not be fetched."""
    stem = name.split("/")[-1]
    close = difflib.get_close_matches(stem, KNOWN_MODELS, n=3, cutoff=0.6)
    if close:
        return close
    # A wrong family but a recognisable scale still narrows it usefully.
    scale = stem.rstrip(".pt")[-1:]
    return [m for m in ("yolo11", "yolov8") if scale in "nsmlx" for m in (f"{m}{scale}.pt",)]


def candidate_urls(name: str) -> list[str]:
    return [f"{BASE}/{tag}/{name}" for tag in RELEASE_TAGS]


def ensure(name: str) -> tuple[bool, str]:
    """Download one checkpoint if absent. Returns (available, detail)."""
    dest = get_settings().weights_dir / name
    if dest.exists() and dest.stat().st_size > 0:
        return True, f"cached {dest.name}"
    errors = []
    for url in candidate_urls(name):
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
                if r.status_code != 200:
                    errors.append(f"HTTP {r.status_code} {url}")
                    continue
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
                tmp.replace(dest)
            return True, f"downloaded {name}"
        except httpx.HTTPError as exc:
            errors.append(str(exc))
    return False, f"could not fetch {name}: {'; '.join(errors[:2])}"


def ensure_for_models(models: list[str]) -> dict[str, str]:
    """Prefetch every .pt a study needs. Architecture YAMLs need no download."""
    out: dict[str, str] = {}
    for m in dict.fromkeys(models):
        if m.endswith(".pt"):
            ok, detail = ensure(m.split("/")[-1])
            out[m] = detail if ok else f"WARNING: {detail}"
    return out
