import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from typing import Optional, Union, List, Callable

WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
DESCRIPTION = "SSDlite320 with a MobileNet‑V3‑Large backbone."


def _freeze_early_backbone(backbone: torch.nn.Module, keep_last: int = 3) -> None:
    """
    Freeze all but the last ``keep_last`` blocks of the backbone's feature extractor.
    """
    # The backbone is an SSDLiteFeatureExtractorMobileNet.
    # Its ``features`` attribute is a ``nn.Sequential`` of Conv‑BN‑Activation blocks.
    feature_blocks = list(backbone.features.children())
    for block in feature_blocks[:-keep_last]:
        for p in block.parameters():
            p.requires_grad = False
    # ``extra`` layers (used for higher‑level features) remain trainable.


def build_model(num_classes: int, imgsz: int, checkpoint: Optional[str]) -> torch.nn.Module:
    """
    Build an SSDlite320 model with a MobileNet‑V3‑Large backbone.

    Args:
        num_classes: total number of classes including background (label 0).
        imgsz: target image size (both min and max size).
        checkpoint: path to a COCO‑pretrained ``.pth`` file or ``None``.

    Returns:
        A ``torch.nn.Module`` ready for the training loop.
    """
    # Construct the COCO‑shaped model without downloading any weights.
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,          # COCO has 80 classes + background = 91
        min_size=imgsz,
        max_size=imgsz,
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
    old_cls_head = model.head.classification_head

    # Try to read the needed attributes directly; fall back to inspection if missing.
    try:
        in_channels: List[int] = old_cls_head.in_channels  # type: ignore
    except AttributeError:
        in_channels = [m[0].in_channels for m in old_cls_head.module_list]  # type: ignore

    try:
        num_anchors: List[int] = old_cls_head.num_anchors  # type: ignore
    except AttributeError:
        # Each sub‑module processes the same number of anchors per location.
        # Derive from the weight shape of the first conv in each module.
        num_anchors = []
        for m in old_cls_head.module_list:  # type: ignore
            conv = m[0]  # first layer is Conv2dNormActivation
            # conv.out_channels = in_channels * num_anchors * num_classes
            # We cannot know num_classes here, so use the original head's count.
            # The original head used 91 classes; compute anchors accordingly.
            anchors = conv.out_channels // 91
            num_anchors.append(anchors)

    try:
        norm_layer: Callable[..., torch.nn.Module] = old_cls_head.norm_layer  # type: ignore
    except AttributeError:
        norm_layer = None  # type: ignore

    # Build a new classification head with the desired number of classes.
    new_cls_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )
    model.head.classification_head = new_cls_head

    return model
