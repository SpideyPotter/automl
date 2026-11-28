import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssd import SSDClassificationHead

WEIGHTS_URL = None
DESCRIPTION = "SSDlite320 with a MobileNetV3‑Large backbone for fast small‑object detection."

def build_model(num_classes: int, imgsz: int, checkpoint: str | None) -> torch.nn.Module:
    """
    Construct an SSDlite320 model with a MobileNetV3‑Large backbone.

    Args:
        num_classes (int): Total number of classes including background (label 0).
        imgsz (int): Desired image size (SSDlite320 uses a fixed 320×320 input; this argument is ignored).
        checkpoint (str | None): Path to a COCO‑pretrained checkpoint file, or None.

    Returns:
        torch.nn.Module: The SSD model ready for training or evaluation.
    """
    # COCO pretrained checkpoint (if provided) expects 91 classes (including background)
    COCO_NUM_CLASSES = 91

    # Build the model with the COCO class count so that a checkpoint can be loaded.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=COCO_NUM_CLASSES,
    )

    # Load checkpoint if supplied and freeze early backbone stages.
    if checkpoint is not None:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)

        # Freeze all but the last three blocks of the backbone (mirroring torchvision's default fine‑tuning).
        blocks = list(model.backbone.body.children())
        for block in blocks[: len(blocks) - 3]:
            block.requires_grad_(False)

    # Replace the classification head to match the required number of classes.
    old_head: SSDClassificationHead = model.head.classification_head
    new_head = SSDClassificationHead(
        in_channels=old_head.in_channels,
        num_anchors=old_head.num_anchors,
        num_classes=num_classes,
    )
    model.head.classification_head = new_head

    return model
