"""Static checks on code the coding agent writes, before it reaches the GPU pod.

This is an allowlist, aimed at the mistakes a language model makes (reaching
for the network to fetch weights, writing files, importing a library the pod
does not have), not a sandbox against a determined attacker. The human
approval step before real training is the actual gate; this keeps obviously
wrong code from ever being smoke-tested.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from automl.training import generated

MAX_CHARS = 40_000
ALLOWED_IMPORTS = {
    "torch", "torchvision", "math", "typing", "collections", "functools",
    "itertools", "dataclasses", "copy", "__future__",
}
# Submodules that read/write files, download, compile or load native code.
BANNED_MODULES = {
    "torch.hub", "torch.jit", "torch.package", "torch.distributed", "torch.multiprocessing",
    "torch.serialization", "torch.utils.cpp_extension", "torch.utils.model_zoo",
    "torch.utils.data", "torch.utils.tensorboard", "torch.testing",
    "torchvision.datasets", "torchvision.io", "torchvision.utils", "torchvision.models._api",
}
BANNED_NAMES = {
    "exec", "eval", "compile", "open", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "breakpoint", "exit", "quit", "help",
    "memoryview", "__builtins__", "__loader__", "__spec__", "__file__",
}
BANNED_ATTRS = {
    "hub", "jit", "package", "distributed", "multiprocessing", "serialization",
    "cpp_extension", "model_zoo", "load_library", "load_state_dict_from_url",
    "download_url_to_file", "get_state_dict", "get_weight", "save", "datasets",
    "io", "os", "sys", "subprocess", "builtins", "importlib", "ctypes", "_C",
    "from_file", "tofile",
}
TOP_LEVEL_CONSTANTS = {"WEIGHTS_URL", "DESCRIPTION"}
BUILD_PARAMS = ["num_classes", "imgsz", "checkpoint"]


@dataclass
class CheckResult:
    problems: list[str] = field(default_factory=list)
    weights_url: str | None = None
    description: str | None = None

    @property
    def ok(self) -> bool:
        return not self.problems


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _module_ok(name: str) -> str | None:
    top = name.split(".", 1)[0]
    if top not in ALLOWED_IMPORTS:
        return f"import of {name!r} is not allowed (allowed: {sorted(ALLOWED_IMPORTS - {'__future__'})})"
    for banned in BANNED_MODULES:
        if name == banned or name.startswith(banned + "."):
            return f"import of {name!r} is not allowed (file, network or native-code access)"
    return None


def check(source: str) -> CheckResult:
    result = CheckResult()
    problems = result.problems
    if len(source) > MAX_CHARS:
        problems.append(f"module is {len(source)} characters; the limit is {MAX_CHARS}")
        return result
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        problems.append(f"syntax error at line {exc.lineno}: {exc.msg}")
        return result

    # Top level: imports, constants, functions and classes only, so importing
    # the module cannot do anything by itself.
    build = None
    for index, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            if isinstance(node, ast.FunctionDef) and node.name == "build_model":
                build = node
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            value = node.value
            if (
                len(names) == len(targets) == 1
                and names[0] in TOP_LEVEL_CONSTANTS
                and isinstance(value, ast.Constant)
                and (value.value is None or isinstance(value.value, str))
            ):
                if names[0] == "WEIGHTS_URL":
                    result.weights_url = value.value
                else:
                    result.description = value.value
                continue
            problems.append(
                f"line {node.lineno}: top-level assignments may only set "
                f"{sorted(TOP_LEVEL_CONSTANTS)} to a string or None"
            )
            continue
        problems.append(f"line {node.lineno}: top-level {type(node).__name__} is not allowed; "
                        "put logic inside functions")

    if build is None:
        problems.append("module must define a top-level function build_model(num_classes, imgsz, checkpoint)")
    else:
        params = [a.arg for a in build.args.args + build.args.kwonlyargs]
        if params != BUILD_PARAMS:
            problems.append(f"build_model parameters must be exactly {BUILD_PARAMS}, got {params}")

    if result.weights_url is not None and not generated.weights_filename(result.weights_url):
        problems.append(
            "WEIGHTS_URL must be None or https://download.pytorch.org/models/<name>-<hash>.pth"
        )

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if why := _module_ok(alias.name):
                    problems.append(f"line {line}: {why}")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append(f"line {line}: relative imports are not allowed")
                continue
            module = node.module or ""
            if why := _module_ok(module):
                problems.append(f"line {line}: {why}")
            for alias in node.names:
                # `from torch import hub` / `from torch import load` would
                # dodge the attribute checks below.
                if alias.name in BANNED_ATTRS or alias.name in ("load", "*"):
                    problems.append(f"line {line}: importing {alias.name!r} from {module} is not allowed")
                elif not _module_ok(module) and (why := _module_ok(f"{module}.{alias.name}")):
                    problems.append(f"line {line}: {why}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"line {line}: {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr != "__init__":
                problems.append(f"line {line}: dunder attribute {node.attr!r} is not allowed")
            elif node.attr in BANNED_ATTRS:
                problems.append(f"line {line}: {_dotted(node) or node.attr!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {line}: global/nonlocal is not allowed")
        elif isinstance(node, ast.Call):
            target = _dotted(node.func) or ""
            if target.endswith(".load") or target == "load":
                weights_only = next((k for k in node.keywords if k.arg == "weights_only"), None)
                if target != "torch.load" or not (
                    weights_only
                    and isinstance(weights_only.value, ast.Constant)
                    and weights_only.value.value is True
                ):
                    problems.append(
                        f"line {line}: only torch.load(checkpoint, map_location=..., weights_only=True) is allowed"
                    )
            for keyword in node.keywords:
                if keyword.arg in ("weights", "weights_backbone") and not (
                    isinstance(keyword.value, ast.Constant) and keyword.value.value is None
                ):
                    problems.append(
                        f"line {line}: {keyword.arg}= must be None; torchvision would download it. "
                        "Load pretrained weights from the checkpoint argument instead"
                    )
                if keyword.arg is None:
                    problems.append(f"line {line}: **kwargs expansion in calls is not allowed")
    # De-duplicate while keeping order, so feedback to the model stays short.
    result.problems = list(dict.fromkeys(problems))
    return result
