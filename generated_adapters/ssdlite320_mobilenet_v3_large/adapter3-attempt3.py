import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from typing import Optional, Callable, List

WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
DESCRIPTION = "SSDlite320 with a MobileNet‑V3‑Large backbone."


def _freeze_early_backbone(backbone: torch.nn.Module, keep_last: int = 3) -> None:
    """
    Freeze all but the last ``keep_last`` blocks of the backbone's feature extractor.
    The backbone is an ``SSDLiteFeatureExtractorMobileNet`` whose ``features`` attribute
    is a ``nn.Sequential`` of convolutional blocks.
    """
    feature_blocks = list(backbone.features.children())
    for block in feature_blocks[:-keep_last]:
        for p in block.parameters():
            p.requires_grad = False
    # ``extra`` layers (higher‑level feature maps) stay trainable.


def build_model(num_classes: int, imgsz: int, checkpoint: Optional[str]) -> torch.nn.Module:
    """
    Build an SSDlite320 model with a MobileNet‑V3‑Large backbone.

    Args:
        num_classes: total number of classes including background (label 0).
        imgsz: target image size (ignored for SSDlite320 which is fixed at 320×320).
        checkpoint: path to a COCO‑pretrained ``.pth`` file or ``None``.

    Returns:
        A ``torch.nn.Module`` ready for training/evaluation.
    """
    # Construct the COCO‑shaped model without downloading any weights.
    # Do NOT pass min_size / max_size – the builder already sets them.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,  # COCO (80 classes + background)
    )

    if checkpoint is not None:
        # Load the provided checkpoint (COCO pretrained) onto CPU.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        # Freeze early backbone stages to avoid divergence when fine‑tuning.
        _freeze_early_backbone(model.backbone, keep_last=3)

    # ------------------------------------------------------------------
    # Replace the classification head to match the required ``num_classes``.
    # ------------------------------------------------------------------
    old_head: SSDLiteClassificationHead = model.head.classification_head

    # These attributes exist on the original head.
    in_channels: List[int] = getattr(old_head, "in_channels")
    num_anchors: List[int] = getattr(old_head, "num_anchors")
    norm_layer: Optional[Callable[..., torch.nn.Module]] = getattr(old_head, "norm_layer", None)

    # Build a new classification head with the desired number of classes.
    new_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )
    model.head.classification_head = new_head

    return model
