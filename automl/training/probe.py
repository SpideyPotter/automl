"""Describe the pod's real torchvision detection API for the coding agent.

The agent's language model writes against its memory of torchvision and
guesses attribute names and checkpoint URLs wrong. This fixed script (never
model-written code) runs in the pod as a short run, and its output goes into
the prompt: builder names and signatures, the published checkpoint URLs, and
the module tree of the closest builders, with the attributes code would read.
"""

from __future__ import annotations

import difflib
import inspect

MAX_TREE_LINES = 120
# Heads are what generated code rebuilds, so show them in more depth.
DEEP_PREFIXES = ("head", "roi_heads", "rpn", "anchor_generator", "box_coder", "transform")


def _describe(module) -> str:
    import torch

    cls = type(module).__name__
    if isinstance(module, torch.nn.Conv2d):
        return f"{cls}(in={module.in_channels}, out={module.out_channels}, k={module.kernel_size})"
    if isinstance(module, torch.nn.Linear):
        return f"{cls}(in={module.in_features}, out={module.out_features})"
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
        return f"{cls}({module.num_features}, eps={module.eps})"
    attrs = []
    for key, value in vars(module).items():
        if key.startswith("_") or key == "training":
            continue
        if isinstance(value, (int, float, str)) or (
            isinstance(value, (list, tuple)) and len(value) <= 8
            and all(isinstance(v, (int, float)) for v in value)
        ):
            attrs.append(f"{key}={value!r}")
    return cls + (f" [{', '.join(attrs[:6])}]" if attrs else "")


def _first_conv_in(module) -> int | None:
    import torch

    for sub in module.modules():
        if isinstance(sub, torch.nn.Conv2d):
            return sub.in_channels
    return None


def facts(model) -> list[str]:
    """Values generated code needs but would otherwise guess at."""
    out = []
    anchors = getattr(model, "anchor_generator", None) or getattr(getattr(model, "rpn", None), "anchor_generator", None)
    if anchors is not None and hasattr(anchors, "num_anchors_per_location"):
        out.append(f"anchor_generator.num_anchors_per_location() = {anchors.num_anchors_per_location()}")
    head = getattr(model, "head", None)
    for name in ("classification_head", "regression_head"):
        part = getattr(head, name, None)
        items = getattr(part, "module_list", None)
        if items is not None:
            chans = [_first_conv_in(m) for m in items]
            out.append(f"in_channels of head.{name}.module_list (per feature map) = {chans}")
    return out


def tree(model) -> list[str]:
    lines: list[str] = []
    for path, module in model.named_modules():
        if not path:
            continue
        depth = path.count(".") + 1
        limit = 4 if path.startswith(DEEP_PREFIXES) else 2
        if depth > limit:
            continue
        # Long ModuleLists (one conv per feature map): show two, count the rest.
        parts = path.split(".")
        if parts[-1].isdigit() and int(parts[-1]) >= 2:
            if int(parts[-1]) == 2:
                lines.append(f"{'  ' * (depth - 1)}{path[:-1]}…: more of the same")
            continue
        if any(p.isdigit() and int(p) >= 2 for p in parts[:-1]):
            continue
        lines.append(f"{'  ' * (depth - 1)}{path}: {_describe(module)}")
        if len(lines) >= MAX_TREE_LINES:
            lines.append("… (truncated)")
            break
    return lines


def run_probe(spec: dict) -> dict:
    import torchvision
    from torchvision.models import detection, get_model_builder, get_model_weights, list_models

    names = sorted(list_models(module=detection))
    wanted = [n for n in spec.get("names", []) if n in names]
    wanted += difflib.get_close_matches(spec.get("model", ""), names, n=2, cutoff=0.3)
    wanted = list(dict.fromkeys(wanted))[:3]
    details = {}
    for name in wanted:
        builder = get_model_builder(name)
        entry: dict = {"signature": f"{name}{inspect.signature(builder)}"}
        try:
            entry["checkpoints"] = [w.url for w in get_model_weights(name)]
        except (ValueError, KeyError):
            entry["checkpoints"] = []
        try:
            model = builder(weights=None, weights_backbone=None, num_classes=91)
            entry["tree"] = tree(model)
            entry["facts"] = facts(model)
            classes = {}
            for path, module in model.named_modules():
                if path.startswith(DEEP_PREFIXES) and path.count(".") <= 1:
                    cls = type(module)
                    if cls.__module__.startswith("torchvision") and cls.__name__ not in classes:
                        classes[cls.__name__] = (
                            f"{cls.__module__}.{cls.__name__}{inspect.signature(cls.__init__)}"
                        )
            entry["head_classes"] = list(classes.values())
        except Exception as exc:  # noqa: BLE001 - a reference, never a failure
            entry["error"] = f"{type(exc).__name__}: {exc}"
        details[name] = entry
    return {"torchvision": torchvision.__version__, "builders": names, "details": details}


def render(probe: dict, limit: int = 7000) -> str:
    """Compact text for the prompt."""
    out = [f"torchvision {probe.get('torchvision')} detection builders: {', '.join(probe.get('builders', []))}"]
    for name, entry in (probe.get("details") or {}).items():
        out.append(f"\n## {entry.get('signature', name)}")
        if entry.get("checkpoints"):
            out.append("published checkpoints: " + ", ".join(entry["checkpoints"]))
        else:
            out.append("published checkpoints: none (use WEIGHTS_URL = None)")
        if entry.get("head_classes"):
            out.append("head classes: " + "; ".join(entry["head_classes"]))
        out.extend(entry.get("facts") or [])
        if entry.get("tree"):
            out.append("module tree (built with num_classes=91):\n" + "\n".join(entry["tree"]))
        if entry.get("error"):
            out.append(f"could not build: {entry['error']}")
    text = "\n".join(out)
    return text if len(text) <= limit else text[:limit] + "\n… (truncated)"
