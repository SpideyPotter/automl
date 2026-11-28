import torch
from torchvision.models.detection import ssd_lite320_mobilenet_v3_large
from torchvision.models.detection.ssd import SSDClassificationHead

WEIGHTS_URL = "https://download.pytorch.org/models/ssd_lite320_mobilenet_v3_large-c8c59c2c.pth"
DESCRIPTION = "SSDlite320 with a MobileNetV3‑Large backbone for fast small‑object detection."

def build_model(num_classes: int, imgsz: int, checkpoint: str | None) -> torch.nn.Module:
    """
    Build an SSDlite320 model with a MobileNetV3‑Large backbone.

    Args:
        num_classes (int): Number of classes including background (label 0).
        imgsz (int): Target image size (both min and max size).
        checkpoint (str | None): Path to a COCO‑pretrained checkpoint file, or None.

    Returns:
        torch.nn.Module: The constructed model ready for training or evaluation.
    """
    # COCO has 91 classes (including background)
    COCO_NUM_CLASSES = 91

    # Build the model with COCO class count to match the checkpoint shape.
    model = ssd_lite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=COCO_NUM_CLASSES,
        min_size=imgsz,
        max_size=imgsz,
    )

    # If a checkpoint is supplied, load it and freeze early backbone stages.
    if checkpoint is not None:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)

        # Freeze all but the last three blocks of the MobileNetV3 backbone.
        # The backbone is stored as model.backbone.body (a nn.Sequential).
        blocks = list(model.backbone.body.children())
        # Keep the last three blocks trainable.
        for block in blocks[: len(blocks) - 3]:
            block.requires_grad_(False)

    # Replace the classification head to match the desired number of classes.
    old_head: SSDClassificationHead = model.head.classification_head
    new_head = SSDClassificationHead(
        in_channels=old_head.in_channels,
        num_anchors=old_head.num_anchors,
        num_classes=num_classes,
    )
    model.head.classification_head = new_head

    return model
