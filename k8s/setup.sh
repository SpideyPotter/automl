#!/usr/bin/env bash
# Runs ONCE inside the GPU pod to install training deps into <mount>/.local.
# torch and CUDA come from the NGC image - never reinstall them here.
set -euo pipefail

MOUNT="${1:-/workspace}"
PREFIX="${MOUNT}/.local"
PY_VER="${2:-3.10}"

export PYTHONPATH="${PREFIX}/lib/python${PY_VER}/site-packages:${PREFIX}/local/lib/python${PY_VER}/dist-packages:${PREFIX}/lib/python${PY_VER}/dist-packages"
export PATH="${PREFIX}/bin:${PREFIX}/local/bin:${PATH}"

echo "== AutoMl pod setup | prefix=${PREFIX} python=${PY_VER}"
echo "-- running as: $(id)"
# Create the writable cache dirs first: Ultralytics probes YOLO_CONFIG_DIR on
# import and silently falls back to /tmp (lost on pod restart) if it is absent.
mkdir -p "${MOUNT}/.cache/ultralytics" "${MOUNT}/.cache/matplotlib"
python -c "import torch; print('image torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Do NOT upgrade pip: with --prefix it still tries to uninstall the image's
# /usr/local/bin/pip, which fails as non-root (runAsUser 1051).
# Pin the index: the image defaults to pypi.ngc.nvidia.com, which has no DNS
# in this cluster and costs five retries before falling through to PyPI.
# Preserve the image's matched torch/torchvision builds during dependency resolution.
CONSTRAINTS="$(mktemp /tmp/automl-image-constraints.XXXXXX)"
trap 'rm -f "$CONSTRAINTS"' EXIT
python - <<'PYCONSTRAINTS' > "$CONSTRAINTS"
from importlib.metadata import version
for name in ("torch", "torchvision"):
    print(f"{name}=={version(name)}")
PYCONSTRAINTS
export PIP_CONFIG_FILE=/dev/null
export PIP_EXTRA_INDEX_URL=""
PIP_OPTS=(--prefix="${PREFIX}" --index-url https://pypi.org/simple --no-cache-dir --constraint "$CONSTRAINTS")
python -m pip install "${PIP_OPTS[@]}" -r "${MOUNT}/trainer/requirements-pod.txt"

# ultralytics depends on opencv-python (non-headless), which installs over
# opencv-python-headless and then fails on import: the NGC image has no
# libGL.so.1. Reinstalling headless last makes its cv2 the one that loads.
python -m pip install "${PIP_OPTS[@]}" --force-reinstall --no-deps "opencv-python-headless>=4.7,<4.12"

python - <<'PY'
import torch, torchvision, ultralytics, numpy, cv2, torchmetrics
from torchmetrics.detection.mean_ap import MeanAveragePrecision
MeanAveragePrecision()
print("torch      ", torch.__version__, "cuda_available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("torchmetrics", torchmetrics.__version__)
print("ultralytics", ultralytics.__version__)
print("numpy      ", numpy.__version__)
print("cv2        ", cv2.__version__)
if torch.cuda.is_available():
    print("gpu        ", torch.cuda.get_device_name(0))
PY

python - "$MOUNT" <<'PYMARKER'
import hashlib
import sys
from pathlib import Path
root = Path(sys.argv[1])
revision = hashlib.sha256(
    (root / "trainer/requirements-pod.txt").read_bytes()
    + (root / "k8s/setup.sh").read_bytes()
).hexdigest()
(root / ".local/.automl_setup_done").write_text(revision)
PYMARKER
echo "== setup complete"
