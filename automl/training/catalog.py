"""Lightweight capabilities shared by request validation and trainer dispatch."""

from automl.training import generated

RTDETR_MODELS = ("rtdetr-l.pt", "rtdetr-x.pt")
YOLO_MODELS = tuple(
    f"{family}{scale}.pt"
    for family in ("yolov8", "yolov10", "yolo11", "yolo12")
    for scale in "nsmlx"
)


def model_family(model: str) -> str:
    """Identify families without importing any training libraries."""
    if model in TORCHVISION_MODELS:
        return model.split("_", 1)[0]
    if generated.lookup(model):
        return generated.FAMILY
    stem = model.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    return "rtdetr" if stem.startswith("rtdetr-") else "yolo"


TORCHVISION_MODELS = {
    "fasterrcnn_resnet50_fpn": "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
    "retinanet_resnet50_fpn": "retinanet_resnet50_fpn_coco-eeacb38b.pth",
    "fcos_resnet50_fpn": "fcos_resnet50_fpn_coco-99b0c9b7.pth",
}
TORCHVISION_ARGS = {
    "epochs",
    "imgsz",
    "batch",
    "pretrained",
    "optimizer",
    "lr0",
    "momentum",
    "weight_decay",
    "workers",
    "seed",
    "patience",
    "cos_lr",
    "lrf",
}


def resolve_engine(model: str, engine: str = "auto") -> str:
    if model in TORCHVISION_MODELS:
        detected = "torchvision"
    elif generated.lookup(model):
        detected = generated.ENGINE
    else:
        detected = "ultralytics"
    resolved = detected if engine == "auto" else engine
    if resolved == generated.ENGINE:
        # Smoke tests run before approval, so the trainer cannot require a
        # registry entry; the API enforces approval when an experiment is queued
        # (see ModelConfig), and the trainer enforces the file hash.
        return resolved
    if resolved == "torchvision":
        if model not in TORCHVISION_MODELS:
            raise ValueError(
                f"unsupported Torchvision model {model!r}; choose {list(TORCHVISION_MODELS)}"
            )
    elif resolved == "ultralytics":
        if not model.endswith((".pt", ".yaml", ".yml")):
            raise ValueError("Ultralytics model must end in .pt or .yaml/.yml")
        stem = model.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if stem.endswith(("-seg", "-pose", "-cls", "-obb")):
            raise ValueError("only object_detection training is currently supported")
    else:
        raise ValueError(f"unknown training engine: {resolved}")
    return resolved


def validate_torchvision_args(args: dict) -> None:
    """Reject ignored options and invalid values before a run is queued."""
    import math

    unknown = set(args) - TORCHVISION_ARGS
    if unknown:
        raise ValueError(f"unsupported Torchvision train args: {sorted(unknown)}")
    if args.get("optimizer", "SGD") not in {"SGD", "Adam", "AdamW"}:
        raise ValueError("Torchvision optimizer must be SGD, Adam, or AdamW")
    if "momentum" in args and args.get("optimizer", "SGD") != "SGD":
        raise ValueError("Torchvision momentum applies only to SGD")
    if "lrf" in args and not args.get("cos_lr", False):
        raise ValueError("Torchvision lrf requires cos_lr=true")
    for key in ("epochs", "imgsz", "batch", "workers", "seed", "patience"):
        if key in args:
            value = args[key]
            minimum = 0 if key in {"workers", "seed", "patience"} else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"Torchvision {key} must be an integer >= {minimum}")
    for key in ("lr0", "momentum", "weight_decay", "lrf"):
        if key in args:
            value = args[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Torchvision {key} must be a finite number")
            if value < 0 or (key == "lr0" and value == 0):
                raise ValueError(f"invalid Torchvision {key}")
            if key in {"momentum", "lrf"} and value > 1:
                raise ValueError(f"Torchvision {key} must be <= 1")
    for key in ("cos_lr", "pretrained"):
        if key in args and not isinstance(args[key], bool):
            raise ValueError(f"Torchvision {key} must be boolean")
