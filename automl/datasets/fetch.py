"""Fetch datasets on the host, never in the pod.

Downloads happen here because the host has reliable egress while pod egress is
unverified, and because caching by URL hash lets several studies share one
download instead of re-fetching per run.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

from automl.core.config import get_settings

CHUNK = 1 << 20
MAX_BYTES = 40 * 1024**3  # refuse absurd downloads rather than fill the host disk


class FetchError(RuntimeError):
    pass


def url_hash(url: str) -> str:
    return hashlib.sha256(url.strip().encode()).hexdigest()[:16]


def detect_source(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if "roboflow" in host:
        return "roboflow"
    if "huggingface.co" in host:
        return "huggingface"
    if "drive.google.com" in host or "docs.google.com" in host:
        return "gdrive"
    return "http"


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    """Reject entries that escape dest. A crafted archive could otherwise write
    anywhere the service user can reach."""
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise FetchError(f"archive entry escapes destination: {member}")
        zf.extractall(dest)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise FetchError(f"archive entry escapes destination: {member.name}")
            if member.issym() or member.islnk():
                raise FetchError(f"archive contains a link entry: {member.name}")
        tf.extractall(dest)


def extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        _safe_extract_zip(archive, dest)
    elif tarfile.is_tarfile(archive):
        _safe_extract_tar(archive, dest)
    else:
        raise FetchError(f"{archive.name} is neither a zip nor a tar archive")


def flatten_single_wrapper(root: Path) -> Path:
    """Collapse the single top-level directory most archives add, so the
    dataset root is where data.yaml lives."""
    entries = [p for p in root.iterdir() if not p.name.startswith(".")]
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for child in list(inner.iterdir()):
            shutil.move(str(child), str(root / child.name))
        inner.rmdir()
    return root


def fetch_http(url: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    name = Path(urlparse(url).path).name or "dataset.zip"
    archive = dest / name
    total = 0
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
        if r.status_code >= 400:
            raise FetchError(f"GET {url} returned HTTP {r.status_code}")
        with archive.open("wb") as fh:
            for chunk in r.iter_bytes(CHUNK):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise FetchError(f"download exceeded {MAX_BYTES} bytes")
                fh.write(chunk)
    if total == 0:
        raise FetchError("download was empty")
    return archive


def fetch(url: str, source: str = "auto") -> tuple[Path, str]:
    """Download and extract into data/<url_hash>/. Returns (dir, source).

    Idempotent: an existing extracted directory is reused, so several studies
    over the same link cost one download.
    """
    settings = get_settings()
    source = detect_source(url) if source == "auto" else source
    h = url_hash(url)
    target = settings.data_dir / h
    marker = target / ".automl_fetched"

    if marker.exists() or (target / ".idts_fetched").exists():
        return target, source

    staging = settings.data_dir / f".{h}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        if source == "http":
            archive = fetch_http(url, staging)
            extract(archive, staging / "x")
            archive.unlink(missing_ok=True)
            payload = flatten_single_wrapper(staging / "x")
        elif source == "gdrive":
            payload = _fetch_gdrive(url, staging)
        elif source == "roboflow":
            payload = _fetch_roboflow(url, staging)
        elif source == "huggingface":
            payload = _fetch_hf(url, staging)
        else:
            raise FetchError(f"unknown source: {source}")

        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(payload), str(target))
        shutil.rmtree(staging, ignore_errors=True)
        marker.write_text(url)
        return target, source
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _fetch_gdrive(url: str, staging: Path) -> Path:
    try:
        import gdown
    except ImportError as exc:
        raise FetchError("gdrive needs the 'fetchers' extra: uv sync --extra fetchers") from exc
    out = staging / "dl"
    out.mkdir(parents=True, exist_ok=True)
    got = gdown.download(url=url, output=str(out) + "/", fuzzy=True, quiet=True)
    if not got:
        raise FetchError("gdown returned nothing; is the Drive link shared publicly?")
    extract(Path(got), staging / "x")
    return flatten_single_wrapper(staging / "x")


def _fetch_roboflow(url: str, staging: Path) -> Path:
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise FetchError("roboflow needs the 'fetchers' extra") from exc
    key = get_settings().roboflow_api_key
    if not key:
        raise FetchError("set AUTOML_ROBOFLOW_API_KEY to download Roboflow datasets")
    parts = [p for p in urlparse(url).path.split("/") if p]
    if len(parts) < 2:
        raise FetchError(f"cannot parse a Roboflow workspace/project from {url}")
    workspace, project = parts[0], parts[1]
    version = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 1
    rf = Roboflow(api_key=key)
    ds = (
        rf.workspace(workspace)
        .project(project)
        .version(version)
        .download("yolov8", location=str(staging / "x"))
    )
    return Path(ds.location)


def _fetch_hf(url: str, staging: Path) -> Path:
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise FetchError("huggingface needs the 'fetchers' extra") from exc
    parts = [p for p in urlparse(url).path.split("/") if p and p != "datasets"]
    if len(parts) < 2:
        raise FetchError(f"cannot parse a HF repo id from {url}")
    repo_id = f"{parts[0]}/{parts[1]}"
    try:
        files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    except Exception as exc:
        raise FetchError(f"cannot list {repo_id} on Hugging Face (gated, private or missing?)") from exc
    # Repos often carry the same data twice (Parquet plus the original
    # archive). Parquet is the one the converter reads, so fetch only that.
    patterns = None
    if any(f.endswith(".parquet") for f in files):
        patterns = ["*.parquet", "**/*.parquet", "*.json", "README.md"]
    path = Path(snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(staging / "x"),
                                  allow_patterns=patterns))
    _extract_split_zips(path)
    return flatten_single_wrapper(path)


def _extract_split_zips(root: Path) -> None:
    """Repos like keremberke/* ship data/train.zip, data/valid.zip, ...

    Each archive becomes a directory named after its split. Smaller preview
    copies ('valid-mini.zip') are skipped so they don't become a fourth split.
    """
    for archive in sorted(root.rglob("*.zip")):
        stem = archive.stem.lower()
        if "mini" in stem or "sample" in stem:
            archive.unlink()
            continue
        extract(archive, archive.with_suffix(""))
        archive.unlink()
