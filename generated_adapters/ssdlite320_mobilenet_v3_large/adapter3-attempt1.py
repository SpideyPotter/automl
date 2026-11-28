import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
DESCRIPTION = "SSDlite320 with a MobileNet‑V3‑Large backbone."


def _freeze_early_backbone(backbone, keep_last: int = 3):
    """
    Freeze all but the last ``keep_last`` blocks of the backbone's feature extractor.
    """
    # The backbone is an instance of SSDLiteFeatureExtractorMobileNet.
    # Its ``features`` attribute is a ``nn.Sequential`` of Conv‑BN‑Activation blocks.
    feature_blocks = list(backbone.features.children())
    for block in feature_blocks[:-keep_last]:
        for p in block.parameters():
            p.requires_grad = False
    # ``extra`` layers (used for higher‑level features) are left trainable.


def build_model(num_classes: int, imgsz: int, checkpoint: str | None) -> torch.nn.Module:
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
    # Existing head provides the needed channel and anchor configuration.
    old_cls_head = model.head.classification_head
    in_channels = getattr(old_cls_head, "in_channels", None)
    num_anchors = getattr(old_cls_head, "num_anchors", None)
    norm_layer = getattr(old_cls_head, "norm_layer", None)

    # Fallback: derive the lists from the module list if attributes are missing.
    if in_channels is None:
        in_channels = [m[0].in_channels for m in old_cls_head.module_list]  # type: ignore
    if num_anchors is None:
        # All locations share the same number of anchors per feature map.
        num_anchors = [len(m[0].weight) // old_cls_head.num_classes for m in old_cls_head.module_list]  # type: ignore

    new_cls_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )
    model.head.classification_head = new_cls_head

    return model
