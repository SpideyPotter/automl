import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssd import SSDClassificationHead
from typing import Optional, List

WEIGHTS_URL = None
DESCRIPTION = "SSDlite320 with a MobileNetV3‑Large backbone."

def _replace_classification_head(model: torch.nn.Module, num_classes: int) -> None:
    """
    Replace the SSD classification head with a new one that has the desired number of classes.
    """
    old_head = model.head.classification_head
    # Direct attribute access – no getattr usage.
    in_channels: List[int] = old_head.in_channels  # type: ignore[assignment]
    num_anchors: List[int] = old_head.num_anchors   # type: ignore[assignment]

    new_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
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
    # SSDlite320 expects a fixed 320×320 input, so we do not pass size arguments.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,  # COCO class count; required to match checkpoint shape.
    )

    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        # Freeze early backbone stages (all but the last three blocks).
        backbone_blocks = list(model.backbone.body.children())
        for block in backbone_blocks[:-3]:
            block.requires_grad_(False)

    # Replace the classification head to output the desired number of classes.
    _replace_classification_head(model, num_classes)

    return model
