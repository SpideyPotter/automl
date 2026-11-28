import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssd import SSDClassificationHead
from typing import Optional

WEIGHTS_URL = None
DESCRIPTION = "SSDlite320 with a MobileNetV3‑Large backbone."

def _replace_classification_head(model: torch.nn.Module, num_classes: int) -> None:
    """
    Replace the SSD classification head with a new one that has the desired number of classes.
    """
    old_head = model.head.classification_head
    # Try to obtain the in_channels and num_anchors from the existing head.
    # Different torchvision versions expose these attributes under different names.
    in_channels = getattr(old_head, "in_channels", None)
    if in_channels is None:
        # Fallback: the backbone stores the list of output channel sizes.
        in_channels = getattr(model.backbone, "out_channels", None)
    num_anchors = getattr(old_head, "num_anchors", None)
    if num_anchors is None:
        # The old head keeps a list of per‑feature‑map anchor counts.
        num_anchors = [len(a) for a in getattr(old_head, "anchor_generator", [])]  # type: ignore[arg-type]

    # Construct the new head.
    new_head = SSDClassificationHead(
        in_channels=in_channels,  # type: ignore[arg-type]
        num_anchors=num_anchors,  # type: ignore[arg-type]
        num_classes=num_classes,
    )
    model.head.classification_head = new_head


def build_model(num_classes: int, imgsz: int, checkpoint: Optional[str]) -> torch.nn.Module:
    """
    Build an SSDlite320 model with a MobileNetV3‑Large backbone.

    Args:
        num_classes: Total number of classes including background (label 0).
        imgsz: Target image size (ignored because SSDlite320 has a fixed 320×320 input).
        checkpoint: Path to a COCO‑pretrained checkpoint file, or ``None`` to start from random weights.

    Returns:
        A ``torch.nn.Module`` ready for training or evaluation.
    """
    # SSDlite320 has a fixed input size of 320, so we do not pass a size argument.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,  # COCO class count; required to match checkpoint shape.
    )

    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        # Freeze early backbone stages (all but the last three blocks).
        # The backbone follows the same pattern as Faster R-CNN: ``backbone.body`` is a Sequential.
        backbone_blocks = list(model.backbone.body.children())
        for block in backbone_blocks[:-3]:
            block.requires_grad_(False)

    # Replace the classification head to output the desired number of classes.
    _replace_classification_head(model, num_classes)

    return model
