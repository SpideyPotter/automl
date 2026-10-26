"""Curated background on the YOLO families.

This is reference prose, not measurement. It is kept here, short and explicit,
rather than retrieved from a vector store: a few kilobytes fits in the prompt,
and embedding it would add an external dependency and a retrieval failure mode
for no benefit at this size.

Written 2026-10; treat specifics as orientation, not authority. Anything
numeric about *your* runs must come from automl.analysis.tools instead.
"""

from __future__ import annotations

FAMILIES: dict[str, str] = {
    "yolov8": (
        "Ultralytics YOLOv8 (2023). Anchor-free detection head, decoupled "
        "classification and regression branches, C2f blocks in the backbone "
        "(a cheaper CSP variant than YOLOv5's C3). Loss combines CIoU for boxes "
        "with distribution focal loss (DFL). Scales n/s/m/l/x. The reliable "
        "baseline: most widely deployed and best documented."
    ),
    "yolov9": (
        "YOLOv9 (2024). Introduces programmable gradient information (PGI) and "
        "GELAN blocks, aimed at preserving gradient signal through deep "
        "networks. Gains are most visible at larger scales."
    ),
    "yolov10": (
        "YOLOv10 (2024). NMS-free training via consistent dual assignments, so "
        "inference skips non-maximum suppression entirely. Mainly a latency "
        "story rather than an accuracy one."
    ),
    "yolo11": (
        "Ultralytics YOLO11 (2024). Successor to v8: C3k2 blocks and a C2PSA "
        "attention module, with a lighter detection head. Typically reaches "
        "v8-level accuracy at fewer parameters and FLOPs, which is why the nano "
        "variant is a strong default on a constrained GPU."
    ),
    "yolo12": (
        "YOLO12 (2025). Attention-centred design with area attention and "
        "residual ELAN blocks, intended to bring transformer-style context "
        "modelling into a real-time budget."
    ),
    "yolo26": (
        "YOLO26 (2025). End-to-end NMS-free, removes the DFL module, and uses "
        "ProgLoss with STAL for small-object recall. Aimed at edge deployment."
    ),
    "rtdetr": (
        "RT-DETR. A detection transformer rather than a YOLO: hybrid encoder "
        "plus IoU-aware query selection, NMS-free by construction. Usually "
        "needs more epochs and more data to converge than a comparable YOLO, "
        "so short studies tend to understate it."
    ),
}

GUIDANCE: dict[str, str] = {
    "scales": (
        "Within a family, n/s/m/l/x trade accuracy for compute roughly "
        "monotonically. Larger scales converge more slowly, so a short epoch "
        "budget systematically favours the smaller ones — a ranking from an "
        "under-trained study often reverses when every run is given room."
    ),
    "pretrained": (
        "COCO-pretrained weights almost always beat training from scratch on "
        "small datasets. Training from scratch needs an architecture YAML "
        "(e.g. yolo11n.yaml) rather than a .pt checkpoint."
    ),
    "imgsz": (
        "Image size is the strongest single lever for small objects: a box "
        "under ~1% of image area has very few pixels at 640. Raising imgsz "
        "costs compute roughly quadratically."
    ),
    "mosaic": (
        "Mosaic augmentation helps generalisation but harms dense small-object "
        "detection by shrinking objects further. close_mosaic disables it for "
        "the final epochs so the model finishes on realistic composition."
    ),
    "batch": (
        "Batch size is bounded by GPU memory. Halving batch is the first "
        "response to CUDA out-of-memory; it slightly changes effective learning "
        "rate, so results are not exactly comparable across batch sizes."
    ),
    "metrics": (
        "mAP50 uses a single IoU threshold of 0.50 and is forgiving about "
        "localisation. mAP50-95 averages over IoU 0.50 to 0.95 and is the "
        "stricter headline number. Precision and recall are reported at a "
        "chosen confidence, so they move with that threshold."
    ),
    "imbalance": (
        "With imbalanced classes, overall mAP is dominated by frequent classes. "
        "Per-class AP read against instance counts separates a genuinely hard "
        "class from one that simply lacks examples."
    ),
}


def as_prompt() -> str:
    lines = ["YOLO model families (background reference, not measurements):"]
    for key, text in FAMILIES.items():
        lines.append(f"- {key}: {text}")
    lines.append("")
    lines.append("General training guidance:")
    for key, text in GUIDANCE.items():
        lines.append(f"- {key}: {text}")
    return "\n".join(lines)


def lookup(topic: str | None = None) -> dict[str, str]:
    """Background entries matching a topic, or everything if none is given.

    Served as a tool rather than pinned into the system prompt: the prompt is
    resent on every tool-calling step, and most questions are about results,
    not architectures. Keeping it on demand cut roughly 800 tokens per step.
    """
    if not topic:
        return {**FAMILIES, **GUIDANCE}
    key = topic.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    hits = {
        name: text
        for name, text in {**FAMILIES, **GUIDANCE}.items()
        if key in name.replace("-", "") or name.replace("-", "") in key
    }
    if hits:
        return hits
    # Fall back to a substring match on the prose.
    return {
        name: text
        for name, text in {**FAMILIES, **GUIDANCE}.items()
        if topic.strip().lower() in text.lower()
    } or {"note": f"no background entry for {topic!r}"}
