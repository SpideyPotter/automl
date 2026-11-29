"""Turn a trainer traceback into something a user can act on.

On a fixed 35GB MIG slice, CUDA OOM is the failure mode people will hit most,
and a raw traceback forces a trip into the logs to learn something the error
text already implies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Diagnosis:
    kind: str
    message: str
    hint: str | None = None

    def render(self) -> str:
        return f"{self.message}\n{self.hint}" if self.hint else self.message


def _halve(text: str) -> str | None:
    """Suggest a smaller batch when we can see what was used."""
    m = re.search(r"\bbatch[=: ]+(\d+)", text, re.I)
    if not m:
        return None
    current = int(m.group(1))
    return str(max(1, current // 2)) if current > 1 else None


RULES: list[tuple[str, str, str, str]] = [
    (
        r"exceeded quota|forbidden: exceeded|ResourceQuota",
        "quota",
        "The GPU quota was full at submission",
        "Another job held the GPU slice. Retry once it has finished.",
    ),
    (
        r"No space left on device|Errno 28",
        "disk_full",
        "The disk ran out of space during training",
        "Free space on the shared volume (old runs and caches), then retry.",
    ),
    (
        r"non-finite training loss|loss is nan|nan loss|loss.*\bnan\b",
        "diverged",
        "Training diverged: the loss became NaN",
        "Retry with a lower learning rate (lr0) or a smaller batch.",
    ),
    (
        r"CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED|out of memory",
        "oom",
        "CUDA out of memory on the GPU slice",
        "Retry with a smaller batch (try halving it) or a lower imgsz. "
        "The MIG slice has 35GB and is not shared with other runs.",
    ),
    (
        r"No such file or directory: '([^']*\.pt)'|load_checkpoint",
        "missing_weights",
        "The model checkpoint could not be loaded",
        "Checkpoint names need the full family prefix, e.g. 'yolov8n.pt' not 'yolo8n.pt'.",
    ),
    (
        r"images not found|Dataset '.*' (?:error|images not found)|missing path",
        "dataset_path",
        "The dataset paths in data.yaml do not resolve inside the pod",
        "data.yaml should use 'path: .' so it works on both the host and in the pod.",
    ),
    (
        r"No labels found|labels.*not found|no valid labels",
        "no_labels",
        "The dataset has images but no usable labels",
        "YOLO expects labels/<split>/<image>.txt alongside images/<split>/.",
    ),
    (
        r"DataLoader worker .*killed|worker.*exited unexpectedly|Bus error|shared memory",
        "shm",
        "A dataloader worker was killed, usually too little shared memory",
        "Lower 'workers', or raise shm_size in the cluster profile.",
    ),
    (
        r"pretrained=false needs an architecture yaml|requires an architecture yaml",
        "scratch_needs_yaml",
        "Training from scratch needs an architecture YAML, not a .pt checkpoint",
        "Use e.g. 'yolov8n.yaml' with pretrained=false.",
    ),
    (
        r"no progress within",
        "never_started",
        "The run was submitted but never reported progress",
        "Usually the pod could not start: check the image name and the GPU quota.",
    ),
    (
        r"pod left Running|pod disappeared|Evicted|OOMKilled",
        "pod_died",
        "The trainer pod stopped while the run was in flight",
        "The pod may have been evicted or killed; the run can be resubmitted.",
    ),
    (
        r"cancelled by operator",
        "cancelled",
        "Cancelled",
        None,
    ),
]


def classify(error_text: str | None) -> Diagnosis | None:
    """Best-effort diagnosis. Returns None when nothing matches, in which case
    callers should show the raw error rather than invent one."""
    if not error_text:
        return None
    for pattern, kind, message, hint in RULES:
        if re.search(pattern, error_text, re.I):
            if kind == "oom":
                smaller = _halve(error_text)
                if smaller:
                    hint = (
                        f"Retry with batch {smaller} (half the current value), "
                        "or lower imgsz."
                    )
            return Diagnosis(kind=kind, message=message, hint=hint)
    return None


def summarise(error_text: str | None) -> str | None:
    """One line for a card, falling back to the first meaningful raw line."""
    d = classify(error_text)
    if d:
        return d.message
    if not error_text:
        return None
    for line in error_text.splitlines():
        line = line.strip()
        if line and not line.startswith(("Traceback", "File ", "  ", "---")):
            return line[:160]
    return error_text.strip().splitlines()[0][:160] if error_text.strip() else None
