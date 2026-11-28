import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssd import SSDClassificationHead
from typing import List, Optional

WEIGHTS_URL = None
DESCRIPTION = "SSDlite320 with a MobileNetV3‑Large backbone."

def _make_new_classification_head(old_head: SSDClassificationHead, num_classes: int) -> SSDClassificationHead:
    """
    Recreate the SSD classification head with the same anchor configuration
    and convolutional input channels, but a different number of output classes.
    """
    # Retrieve the per‑feature‑map input channel counts from the old conv layers.
    in_channels: List[int] = [conv.in_channels for conv in old_head.cls_logits]  # type: ignore[attr-defined]

    # ``num_anchors`` is stored as a list on the old head.
    num_anchors: List[int] = old_head.num_anchors  # type: ignore[attr-defined]

    # Build a fresh head with the desired number of classes (including background).
    new_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
    )
    return new_head


def build_model(num_classes: int, imgsz: int, checkpoint: Optional[str]) -> torch.nn.Module:
    """
    Construct an SSDlite320 model with a MobileNetV3‑Large backbone.

    Args:
        num_classes: Total number of classes including background (label 0).
        imgsz: Target image size (ignored; SSDlite320 expects 320×320 inputs).
        checkpoint: Path to a COCO‑pretrained checkpoint file, or ``None`` for random init.

    Returns:
        A ``torch.nn.Module`` ready for training or evaluation.
    """
    # The model is defined for a fixed 320×320 input, so we keep the defaults.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,  # COCO class count to match checkpoint shape.
    )

    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        # Freeze early backbone stages, leaving the last three blocks trainable.
        backbone_blocks = list(model.backbone.body.children())
        for block in backbone_blocks[:-3]:
            block.requires_grad_(False)

    # Replace the classification head with one that matches the required class count.
    old_head = model.head.classification_head
    model.head.classification_head = _make_new_classification_head(old_head, num_classes)

    return model
