import torch
import torch.nn as nn
from typing import List, Optional, Callable

from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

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


def _extract_head_params(old_head: SSDLiteClassificationHead):
    """
    Retrieve ``in_channels``, ``num_anchors`` and ``norm_layer`` from an existing
    ``SSDLiteClassificationHead``.  If the attributes are not present (as in some
    torchvision versions), they are inferred from the internal ``module_list``.
    """
    # norm_layer is optional; if missing, default to None.
    try:
        norm_layer = old_head.norm_layer  # type: ignore[attr-defined]
    except AttributeError:
        norm_layer = None

    # Try the straightforward attributes first.
    try:
        in_channels = old_head.in_channels  # type: ignore[attr-defined]
        num_anchors = old_head.num_anchors  # type: ignore[attr-defined]
        return in_channels, num_anchors, norm_layer
    except AttributeError:
        pass

    # Fallback: infer from the internal module list.
    # Different torchvision releases expose the list as ``module_list`` or ``cls_headers``.
    if hasattr(old_head, "module_list"):
        module_list = old_head.module_list  # type: ignore[attr-defined]
    elif hasattr(old_head, "cls_headers"):
        module_list = old_head.cls_headers  # type: ignore[attr-defined]
    else:
        raise RuntimeError("Cannot locate classification head sub‑modules.")

    in_channels: List[int] = []
    num_anchors: List[int] = []

    # The old model was built with COCO (91 classes including background).
    old_num_classes = 91

    for seq in module_list:
        # Each entry is a ``nn.Sequential`` whose first layer is a Conv2d.
        conv = None
        for layer in seq:
            if isinstance(layer, nn.Conv2d):
                conv = layer
                break
        if conv is None:
            raise RuntimeError("Expected Conv2d in classification head sequence.")
        in_channels.append(conv.in_channels)
        # out_channels = num_anchors_i * old_num_classes
        num_anchors.append(conv.out_channels // old_num_classes)

    return in_channels, num_anchors, norm_layer


def build_model(num_classes: int, imgsz: int, checkpoint: Optional[str]) -> torch.nn.Module:
    """
    Build an SSDlite320 model with a MobileNet‑V3‑Large backbone.

    Args:
        num_classes: total number of classes including background (label 0).
        imgsz: target image size (SSDlite320 is fixed at 320×320, so this argument is ignored).
        checkpoint: path to a COCO‑pretrained ``.pth`` file or ``None``.

    Returns:
        A ``torch.nn.Module`` ready for training/evaluation.
    """
    # Construct the COCO‑shaped model without downloading any weights.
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
    old_head = model.head.classification_head  # type: SSDLiteClassificationHead
    in_channels, num_anchors, norm_layer = _extract_head_params(old_head)

    new_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )
    model.head.classification_head = new_head

    return model
