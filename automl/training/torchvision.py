"""Torchvision detection training on the shared, prepared YOLO dataset.

Heavy dependencies are imported only in the trainer. Label zero is reserved for
background; dataset class IDs are shifted by one and restored in report rows.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import yaml

from automl.datasets.validate import IMAGE_EXTS, _label_for
from automl.training.catalog import TORCHVISION_MODELS, validate_torchvision_args


def read_boxes(label: Path, width: int, height: int, n_classes: int):
    boxes, labels = [], []
    if not label.exists():
        return boxes, labels
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{label}: expected detection labels with five values")
        cid, cx, cy, w, h = map(float, values)
        if not all(math.isfinite(v) for v in (cid, cx, cy, w, h)):
            raise ValueError(f"{label}: non-finite annotation")
        if not cid.is_integer() or not 0 <= cid < n_classes or w <= 0 or h <= 0:
            raise ValueError(f"{label}: invalid class or box dimensions")
        x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
        x2, y2 = (cx + w / 2) * width, (cy + h / 2) * height
        # Permit harmless rounding at image boundaries, reject real overflows.
        if min(x1, y1) < -1e-3 or x2 > width + 1e-3 or y2 > height + 1e-3:
            raise ValueError(f"{label}: box outside image")
        boxes.append([max(0, x1), max(0, y1), min(width, x2), min(height, y2)])
        labels.append(int(cid) + 1)
    return boxes, labels


class DetectionDataset:
    def __init__(self, data_yaml: Path, split: str, limit: int | None = None):
        cfg = yaml.safe_load(data_yaml.read_text())
        root = Path(cfg.get("path", "."))
        if not root.is_absolute():
            root = data_yaml.parent / root
        names = cfg["names"]
        self.names = (
            [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
            if isinstance(names, dict)
            else list(names)
        )
        self.images = sorted(
            p
            for p in (root / cfg[split]).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not self.images:
            raise ValueError(f"{split} split contains no images")
        if limit:
            # Smoke tests: a fixed, sorted prefix so a retry sees the same images.
            self.images = self.images[:limit]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        path = self.images[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            tensor = pil_to_tensor(image).float() / 255
        boxes, labels = read_boxes(_label_for(path), width, height, len(self.names))
        return tensor, {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
        }


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_model(cfg, n_classes, imgsz):
    import torch
    from torchvision.models import detection

    name = cfg["model"]
    factory = getattr(detection, name)
    # Disable both detection and backbone downloads, including random-init runs.
    model = factory(
        weights=None,
        weights_backbone=None,
        num_classes=n_classes + 1,
        min_size=imgsz,
        max_size=imgsz,
    )
    if cfg.get("pretrained", True):
        checkpoint = Path(cfg["weights_dir"]) / TORCHVISION_MODELS[name]
        if not checkpoint.is_file():
            raise ValueError(f"prefetched Torchvision checkpoint missing: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # Always replace the class-dependent layers, even when class counts match.
        prefix = (
            "roi_heads.box_predictor."
            if name.startswith("fasterrcnn")
            else "head.classification_head.cls_logits."
        )
        state = {key: value for key, value in state.items() if not key.startswith(prefix)}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith(prefix) for k in missing):
            raise ValueError(f"incompatible pretrained checkpoint: {missing}, {unexpected}")
        if name.startswith("fasterrcnn"):
            # Match the epsilon used by official COCO V1 Faster R-CNN weights.
            for layer in model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eps = 0.0
        freeze_pretrained_backbone(model.backbone.body)
    return model


def freeze_pretrained_backbone(body, trainable=("layer2", "layer3", "layer4")):
    """Reproduce torchvision's pretrained-detector backbone setup.

    weights=None (needed to keep downloads off) makes torchvision build the
    from-scratch variant: plain trainable BatchNorm and all five stages
    trainable. With the checkpoint's eps=0 running statistics, trainable
    BatchNorm affine parameters receive unbounded gradients and Faster R-CNN
    diverges within a few iterations. Pretrained torchvision detectors use
    FrozenBatchNorm2d and train only the last three stages by default.
    """
    import torch
    from torchvision.ops import FrozenBatchNorm2d

    def replace(module):
        for child_name, child in module.named_children():
            if isinstance(child, torch.nn.BatchNorm2d):
                frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
                frozen.weight.copy_(child.weight.detach())
                frozen.bias.copy_(child.bias.detach())
                frozen.running_mean.copy_(child.running_mean)
                frozen.running_var.copy_(child.running_var)
                setattr(module, child_name, frozen)
            else:
                replace(child)

    replace(body)
    for param_name, param in body.named_parameters():
        if not param_name.startswith(trainable):
            param.requires_grad_(False)


def evaluate(model, loader, device, names):
    import torch
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    metric50 = MeanAveragePrecision(
        box_format="xyxy", iou_type="bbox", iou_thresholds=[0.5], class_metrics=True
    )
    counts = [0] * len(names)
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            predictions = model([image.to(device) for image in images])
            preds = []
            for prediction in predictions:
                keep = (prediction["labels"] > 0) & (prediction["labels"] <= len(names))
                preds.append(
                    {
                        key: prediction[key][keep].detach().cpu()
                        for key in ("boxes", "labels", "scores")
                    }
                )
            truths = [{key: target[key] for key in ("boxes", "labels")} for target in targets]
            for truth in truths:
                for label in truth["labels"].tolist():
                    counts[label - 1] += 1
            metric.update(preds, truths)
            metric50.update(preds, truths)
    result, result50 = metric.compute(), metric50.compute()

    def score(value):
        value = float(value)
        return value if math.isfinite(value) and value >= 0 else None

    rows = []
    ap50 = dict(
        zip(
            result50["classes"].reshape(-1).tolist(), result50["map_per_class"].reshape(-1).tolist()
        )
    )
    for cid, ap in zip(
        result["classes"].reshape(-1).tolist(), result["map_per_class"].reshape(-1).tolist()
    ):
        if counts[cid - 1] == 0:
            continue
        rows.append(
            {
                "class_id": cid - 1,
                "class": names[cid - 1],
                "instances": counts[cid - 1],
                "map50_95": score(ap),
                "map50": score(ap50.get(cid, -1)),
            }
        )
    return {"map50": score(result["map_50"]), "map50_95": score(result["map"])}, rows


class TorchvisionAdapter:
    name = "torchvision"
    task = "object_detection"

    def train(self, cfg, run_dir, events):
        return train_detection(
            cfg,
            run_dir,
            events,
            engine=self.name,
            build=lambda n_classes, imgsz: build_model(cfg, n_classes, imgsz),
            notes={"backbone_batchnorm": "frozen running statistics"},
        )


def train_detection(cfg, run_dir, events, *, engine, build, notes=None, limits=None):
    """The shared detection loop for Torchvision and generated models.

    build(n_classes, imgsz) returns a model with the torchvision detection
    interface. limits={"train": n, "val": m} truncates the splits (smoke tests).
    """
    task = "object_detection"
    limits = limits or {}
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    args = dict(cfg.get("train_args", {}))
    validate_torchvision_args(args)
    seed = args.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    device_name = str(cfg.get("device", "cpu"))
    if device_name not in ("cpu", "mps"):
        if "," in device_name:
            raise ValueError("Torchvision adapter supports one device per experiment")
        device_name = device_name if device_name.startswith("cuda") else f"cuda:{device_name}"
    device = torch.device(device_name)
    epochs, imgsz, batch = args.get("epochs", 100), args.get("imgsz", 640), args.get("batch", 2)
    train = DetectionDataset(Path(cfg["data"]), "train", limits.get("train"))
    val = DetectionDataset(Path(cfg["data"]), "val", limits.get("val"))
    options = {
        "batch_size": batch,
        "num_workers": args.get("workers", 0),
        "collate_fn": collate,
    }
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    model = build(len(train.names), imgsz).to(device)
    optimizer_name = args.get("optimizer", "SGD")
    lr = args.get("lr0", 0.005 if optimizer_name == "SGD" else 0.001)
    optimizer_kwargs = {"lr": lr, "weight_decay": args.get("weight_decay", 0.0005)}
    if optimizer_name == "SGD":
        optimizer_kwargs["momentum"] = args.get("momentum", 0.9)
    optimizer = getattr(torch.optim, optimizer_name)(model.parameters(), **optimizer_kwargs)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr * args.get("lrf", 0.01)
        )
        if args.get("cos_lr", False)
        else None
    )
    output = run_dir / "torchvision"
    checkpoints = output / "weights"
    checkpoints.mkdir(parents=True, exist_ok=True)
    resolved = {
        **args,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "seed": seed,
        "workers": options["num_workers"],
        "optimizer": optimizer_name,
        "lr0": lr,
        "weight_decay": optimizer_kwargs["weight_decay"],
        "patience": args.get("patience", 0),
        "cos_lr": args.get("cos_lr", False),
        **({"momentum": optimizer_kwargs["momentum"]} if optimizer_name == "SGD" else {}),
        **({"lrf": args.get("lrf", 0.01)} if scheduler else {}),
        "pretrained": cfg.get("pretrained", True),
        "device": str(device),
        "resize": "preserve aspect ratio; longest side capped at imgsz",
        **(notes or {}),
    }
    (output / "args.yaml").write_text(yaml.safe_dump(resolved))
    events.emit(
        "start", engine=engine, task=task, model=cfg["model"], train_args=resolved
    )
    best, best_rows, best_epoch, best_score = {}, [], None, -1.0
    completed = 0
    for epoch in range(1, epochs + 1):
        model.train()
        # Support batches of one without invalid backbone BatchNorm statistics.
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
        losses_sum = {}
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite training loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for key, value in losses.items():
                losses_sum[key] = losses_sum.get(key, 0.0) + float(value.detach())
        metrics, rows = evaluate(model, val_loader, device, train.names)
        if metrics["map50_95"] is None:
            raise ValueError("validation contains no evaluable detection ground truth")
        completed = epoch
        score = metrics["map50_95"]
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model": cfg["model"],
            "engine": engine,
            "task": task,
            "class_names": train.names,
            "label_offset": 1,
            "epoch": epoch,
            "train_args": resolved,
            "metrics": metrics,
        }
        torch.save(checkpoint, checkpoints / "last.pt")
        if score > best_score:
            best, best_rows, best_epoch, best_score = metrics, rows, epoch, score
            torch.save(checkpoint, checkpoints / "best.pt")
        events.emit(
            "epoch",
            epoch=epoch,
            total_epochs=epochs,
            losses={k: round(v / len(train_loader), 5) for k, v in losses_sum.items()},
            lr={"pg0": optimizer.param_groups[0]["lr"]},
            **metrics,
        )
        if scheduler:
            scheduler.step()
        patience = args.get("patience", 0)
        if patience and epoch - best_epoch >= patience:
            break
    return {
        "model": cfg["model"],
        "name": cfg.get("name", "train"),
        "pretrained": cfg.get("pretrained", True),
        "epochs_requested": epochs,
        "epochs_completed": completed,
        "best_epoch": best_epoch,
        "save_dir": str(output),
        "metrics": best,
        "per_class": best_rows,
        "params": sum(p.numel() for p in model.parameters()),
        "evaluation": {
            "implementation": "torchmetrics/pycocotools",
            "iou_thresholds": "0.50:0.05:0.95",
            "max_detections": 100,
            "precision_recall": "not reported; no shared operating threshold",
        },
    }
