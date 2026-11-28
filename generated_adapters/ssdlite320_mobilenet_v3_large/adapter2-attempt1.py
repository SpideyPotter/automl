import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssd import SSDClassificationHead

WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-68e7c8c5.pth"
DESCRIPTION = "SSDlite320 with a MobileNetV3‑Large backbone."

def build_model(num_classes: int, imgsz: int, checkpoint: str | None) -> torch.nn.Module:
    """
    Build an SSDlite320 model with a MobileNetV3‑Large backbone.

    Args:
        num_classes: Total number of classes including background (label 0).
        imgsz: Target image size (both height and width). Passed as the ``size`` argument.
        checkpoint: Path to a COCO‑pretrained checkpoint file, or ``None``.

    Returns:
        A ``torch.nn.Module`` ready for training or evaluation following the
        torchvision detection API.
    """
    # Construct the model with COCO class count (91) and the desired image size.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,
        size=imgsz,
    )

    # If a checkpoint is supplied, load it and freeze early backbone stages.
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        # Freeze all but the last three blocks of the MobileNetV3 backbone.
        # This mirrors torchvision's default fine‑tuning strategy.
        backbone_blocks = list(model.backbone.body.children())
        for block in backbone_blocks[:-3]:
            block.requires_grad_(False)

    # Replace the classification head to match the target number of classes.
    # ``in_channels`` and ``num_anchors`` are taken from the existing head.
    in_channels = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
    )

    return model
