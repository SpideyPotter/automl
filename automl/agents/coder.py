"""Coding agent: writes a model builder for a detector that is not in the catalog.

Flow, per request:

1. The language model writes one module defining build_model(). It writes only
   the model; data loading, the training loop and mAP evaluation are the
   shared Torchvision-engine code, so results stay comparable.
2. codecheck.check() rejects modules that import, read, write or download
   anything they should not. Problems go back to the model as feedback.
3. The module is smoke-tested as a 1-epoch run on a few images, queued like any
   other run (it jumps the queue) in a hidden per-dataset study. A crash
   log goes back to the model as feedback.
4. After a passing smoke test the adapter waits for a person. Only approval
   adds it to the registry, which is what lets real experiments use it.

Steps 1-3 repeat up to MAX_ATTEMPTS times. Work runs on a background thread
and resumes from the database after an API restart.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlmodel import select

from automl.agents import codecheck
from automl.analysis import assistant
from automl.core.config import get_settings
from automl.core.db import (
    AdapterStatus,
    CodedAdapter,
    Dataset,
    DatasetStatus,
    Run,
    RunState,
    Study,
    StudyStatus,
    session,
)
from automl.datasets import weights
from automl.training import generated
from automl.training.catalog import RTDETR_MODELS, TORCHVISION_MODELS, YOLO_MODELS

log = logging.getLogger("automl.coder")

MAX_ATTEMPTS = 5
# What the trainer pod runs (NGC pytorch:24.10). The model writes against its
# memory of torchvision, so naming the version cuts down on wrong API guesses.
RUNTIME = "torch 2.5, torchvision 0.20, Python 3.10"
POLL_SECONDS = 3.0
SMOKE_ARGS = {"epochs": 1, "imgsz": 320, "batch": 2, "workers": 0}
SMOKE_LIMITS = {"train": 16, "val": 8}
FEEDBACK_CHARS = 6000
LOG_TAIL_LINES = 80

SYSTEM = """You write one Python module that adds a new object detection architecture to an \
existing training system. The system already owns the dataset, training loop, optimizer, \
checkpoints and mAP evaluation. Your module only builds the model.

Contract:
- Define build_model(num_classes, imgsz, checkpoint) returning a torch.nn.Module.
- num_classes counts background: label 0 is background, dataset classes are 1..num_classes-1.
- The model follows the torchvision detection API. In train mode, model(images, targets) \
takes a list of float CHW tensors in [0, 1] (sizes vary) and a list of dicts with "boxes" \
(FloatTensor[N, 4], absolute xyxy pixels; N may be 0) and "labels" (Int64Tensor[N]), and \
returns a dict of scalar loss tensors. In eval mode, model(images) returns one dict per image \
with "boxes" (xyxy pixels in that image's coordinates), "labels" and "scores".
- imgsz is the target image size; pass it as min_size/max_size (or the architecture's \
equivalent) where supported.
- checkpoint is the local path of the file WEIGHTS_URL names when pretrained weights are \
requested, otherwise None. Load it only with torch.load(checkpoint, map_location="cpu", \
weights_only=True). Build the COCO-shaped model, load the checkpoint, then replace the \
class-count-dependent head, as in the example. Torchvision must never download anything: \
always pass weights=None and weights_backbone=None.
- WEIGHTS_URL: a COCO checkpoint of the exact form \
https://download.pytorch.org/models/<name>-<hash>.pth that matches the architecture, or None \
if you are not certain that exact file exists. The host verifies the hash in the name.
- DESCRIPTION: one sentence.
- Allowed imports: torch, torchvision, math, typing, collections, functools, itertools, \
dataclasses, copy. Nothing else is installed. Do not read or write files except that one \
torch.load, use the network, spawn processes, or use exec, eval, open, getattr, dunder \
attributes, torch.hub, torch.save or torch.jit.
- Runtime: {runtime}. Use only names that exist in that torchvision release; if unsure \
of a module's attributes, compute them (for example from the backbone's out_channels) \
instead of reading attributes you are not certain exist.
- The top level may contain only imports, WEIGHTS_URL, DESCRIPTION, functions and classes.
- The training loop puts BatchNorm layers in eval mode every epoch. With weights=None, \
torchvision leaves the whole backbone trainable, which diverges to NaN when fine-tuning a \
checkpoint. When checkpoint is not None, freeze the early backbone stages as in the example.

Example (Faster R-CNN, MobileNetV3 backbone):
```python
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

WEIGHTS_URL = "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
DESCRIPTION = "Faster R-CNN with a MobileNetV3-Large FPN backbone."


def build_model(num_classes, imgsz, checkpoint):
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None, weights_backbone=None, num_classes=91, min_size=imgsz, max_size=imgsz
    )
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        # Train only the last backbone stages, like torchvision's pretrained default.
        blocks = list(model.backbone.body.children())
        for block in blocks[: len(blocks) - 3]:
            block.requires_grad_(False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
```

Reply with one line starting "SUMMARY:" that says how you built the model, then the complete \
module in a single ```python block. No other text."""


class CoderError(ValueError):
    """A request the agent will not start, with a reason for the person."""


_threads: dict[int, threading.Thread] = {}
_threads_lock = threading.Lock()


# ---- requests and decisions ------------------------------------------------
def request(study_id: int, model: str, description: str) -> CodedAdapter:
    model = model.strip()
    description = description.strip()
    if not generated.MODEL_ID.match(model):
        raise CoderError(
            "model id must be 3-64 characters: lowercase letters, digits and underscores, "
            "starting with a letter (for example ssdlite320_mobilenet_v3_large)"
        )
    if model in TORCHVISION_MODELS or f"{model}.pt" in (*YOLO_MODELS, *RTDETR_MODELS):
        raise CoderError(f"{model!r} is already in the catalog; queue it as a normal experiment")
    if generated.lookup(model):
        raise CoderError(f"{model!r} already has an approved adapter; queue it as a normal experiment")
    if not 1 <= len(description) <= 2000:
        raise CoderError("describe the model in 1-2000 characters")
    ok, why = assistant.available()
    if not ok:
        raise assistant.AssistantUnavailable(why)
    with session() as s:
        study = s.get(Study, study_id)
        if study is None:
            raise CoderError(f"no study {study_id}")
        dataset = s.get(Dataset, study.dataset_id)
        if dataset is None or dataset.status is not DatasetStatus.ready:
            raise CoderError("the study's dataset must be ready before generating an adapter")
        busy = s.exec(
            select(CodedAdapter).where(
                CodedAdapter.model == model,
                CodedAdapter.status.in_([
                    AdapterStatus.generating, AdapterStatus.smoke_test,
                    AdapterStatus.awaiting_approval,
                ]),
            )
        ).first()
        if busy:
            raise CoderError(f"adapter #{busy.id} for {model!r} is already {busy.status.value}")
        adapter = CodedAdapter(model=model, description=description, study_id=study_id)
        s.add(adapter)
        s.commit()
        s.refresh(adapter)
    _spawn(adapter.id)
    return adapter


def approve(adapter_id: int) -> CodedAdapter:
    with session() as s:
        adapter = s.get(CodedAdapter, adapter_id)
        if adapter is None:
            raise CoderError(f"no adapter {adapter_id}")
        if adapter.status is not AdapterStatus.awaiting_approval:
            raise CoderError(f"adapter is {adapter.status.value}, not awaiting approval")
        # Approve the bytes that were reviewed and smoke-tested, nothing else.
        data = (generated.root() / adapter.code_path).read_bytes()
        if generated.sha256_bytes(data) != adapter.code_sha256:
            raise CoderError("the adapter file changed on disk after its smoke test; not approving it")
        if generated.lookup(adapter.model):
            raise CoderError(f"{adapter.model!r} already has an approved adapter")
        generated.register(adapter.model, {
            "path": adapter.code_path,
            "sha256": adapter.code_sha256,
            "weights_url": adapter.weights_url,
            "weights": generated.weights_filename(adapter.weights_url),
            "description": adapter.summary or adapter.description,
            "adapter_id": adapter.id,
        })
        adapter.status = AdapterStatus.approved
        adapter.decided_at = datetime.now(UTC)
        s.add(adapter)
        s.commit()
        s.refresh(adapter)
        return adapter


def reject(adapter_id: int) -> CodedAdapter:
    with session() as s:
        adapter = s.get(CodedAdapter, adapter_id)
        if adapter is None:
            raise CoderError(f"no adapter {adapter_id}")
        if adapter.status is not AdapterStatus.awaiting_approval:
            raise CoderError(f"adapter is {adapter.status.value}, not awaiting approval")
        adapter.status = AdapterStatus.rejected
        adapter.decided_at = datetime.now(UTC)
        s.add(adapter)
        s.commit()
        s.refresh(adapter)
        return adapter


def recover() -> int:
    """Resume adapters a restart interrupted. Called by the API at startup."""
    with session() as s:
        ids = [
            a.id for a in s.exec(select(CodedAdapter)).all() if a.status.active
        ]
    for adapter_id in ids:
        _spawn(adapter_id)
    return len(ids)


def for_study(study_id: int) -> list[CodedAdapter]:
    with session() as s:
        return list(s.exec(
            select(CodedAdapter)
            .where(CodedAdapter.study_id == study_id)
            .order_by(CodedAdapter.id.desc())
        ).all())


def code_of(adapter: CodedAdapter) -> str | None:
    if not adapter.code_path:
        return None
    try:
        return (generated.root() / adapter.code_path).read_text()
    except OSError:
        return None


# ---- the loop ----------------------------------------------------------------
def _spawn(adapter_id: int) -> None:
    with _threads_lock:
        thread = _threads.get(adapter_id)
        if thread and thread.is_alive():
            return
        thread = threading.Thread(
            target=work, args=(adapter_id,), name=f"automl-coder-{adapter_id}", daemon=True
        )
        _threads[adapter_id] = thread
        thread.start()


def work(adapter_id: int) -> None:
    """Drive one adapter to awaiting_approval or failed. Safe to re-enter."""
    try:
        _work(adapter_id)
    except Exception as exc:  # the thread must leave a terminal, explained state
        log.exception("coding agent failed for adapter %s", adapter_id)
        _update(adapter_id, status=AdapterStatus.failed, error=f"{type(exc).__name__}: {exc}")


def _work(adapter_id: int) -> None:
    with session() as s:
        adapter = s.get(CodedAdapter, adapter_id)
        if adapter is None or not adapter.status.active:
            return
        attempts = adapter.attempts
        model, description, study_id = adapter.model, adapter.description, adapter.study_id

    dataset = _dataset_for(study_id)
    reference = api_reference(adapter_id, dataset, model)
    while True:
        last = attempts[-1] if attempts else None
        # Resume: an attempt that was smoke-testing when the API restarted.
        if last and last.get("smoke_run_id") and "outcome" not in last:
            _update(adapter_id, status=AdapterStatus.smoke_test)
            run = wait_for_run(last["smoke_run_id"])
            passed, feedback = smoke_verdict(run)
            last["outcome"] = "passed" if passed else "failed"
            if passed:
                _update(adapter_id, attempts=attempts, status=AdapterStatus.awaiting_approval,
                        error=None)
                return
            last["feedback"] = feedback
            _update(adapter_id, attempts=attempts)
            continue
        if len(attempts) >= MAX_ATTEMPTS:
            reason = (last or {}).get("feedback") or "no attempt produced a working adapter"
            _update(adapter_id, status=AdapterStatus.failed,
                    error=f"gave up after {MAX_ATTEMPTS} attempts. Last problem:\n{reason}")
            return

        number = len(attempts) + 1
        _update(adapter_id, status=AdapterStatus.generating)
        earlier = [a["feedback"].splitlines()[0][:300] for a in attempts[:-1] if a.get("feedback")]
        previous = (last or {}).get("reply"), (last or {}).get("feedback")
        reply = _generate(model, description, dataset, *previous, earlier=earlier, reference=reference)
        summary, code = parse_reply(reply)
        attempt: dict = {"n": number, "reply": reply[:20000], "summary": summary}
        attempts.append(attempt)
        if code is None:
            attempt["outcome"] = "failed"
            attempt["feedback"] = "The reply had no ```python block. Reply in the required format."
            _update(adapter_id, attempts=attempts)
            continue

        rel = Path(generated.ADAPTER_DIR) / model / f"adapter{adapter_id}-attempt{number}.py"
        path = generated.root() / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = code.encode()
        path.write_bytes(data)
        sha = generated.sha256_bytes(data)
        attempt.update(code_path=str(rel), sha256=sha)

        result = codecheck.check(code)
        if not result.ok:
            attempt["outcome"] = "failed"
            attempt["problems"] = result.problems
            attempt["feedback"] = "Static checks rejected the module:\n- " + "\n- ".join(result.problems)
            _update(adapter_id, attempts=attempts, code_path=str(rel), code_sha256=sha)
            continue

        weights_file = generated.weights_filename(result.weights_url)
        if weights_file:
            ok, detail = weights.ensure_pytorch_checkpoint(weights_file)
            if not ok:
                attempt["outcome"] = "failed"
                attempt["feedback"] = (
                    f"WEIGHTS_URL could not be used: {detail}. A 403 or 404 means no file "
                    "with that name is published. Use the exact published filename, or set "
                    "WEIGHTS_URL = None."
                )
                _update(adapter_id, attempts=attempts, code_path=str(rel), code_sha256=sha)
                continue

        run_id = _queue_smoke(adapter_id, number, dataset, model, str(rel), sha, weights_file)
        attempt["smoke_run_id"] = run_id
        _update(
            adapter_id,
            attempts=attempts,
            status=AdapterStatus.smoke_test,
            code_path=str(rel),
            code_sha256=sha,
            weights_url=result.weights_url,
            summary=result.description or summary,
        )
        # Loop back: the resume branch above waits for and judges this run.


def _update(adapter_id: int, attempts: list | None = None, **fields) -> None:
    with session() as s:
        adapter = s.get(CodedAdapter, adapter_id)
        if attempts is not None:
            adapter.attempts_json = CodedAdapter.dumps(attempts)
        for key, value in fields.items():
            setattr(adapter, key, value)
        s.add(adapter)
        s.commit()


def _dataset_for(study_id: int) -> Dataset:
    with session() as s:
        study = s.get(Study, study_id)
        dataset = s.get(Dataset, study.dataset_id)
        s.expunge(dataset)
        return dataset


def _generate(
    model, description, dataset, previous_reply=None, feedback=None, earlier=(), reference=None
) -> str:
    import litellm

    settings = get_settings()
    context = {
        "model_id": model,
        "request": description,
        "dataset": {
            "classes": dataset.n_classes,
            "train_images": dataset.stats.get("splits", {}).get("train", {}).get("images"),
        },
    }
    user = json.dumps(context)
    if reference:
        user += (
            "\n\nReference, read from the pod's installed torchvision. Trust it over memory: "
            "use these builder names, checkpoint URLs, attributes and constructor signatures.\n"
            + reference
        )
    messages = [
        {"role": "system", "content": SYSTEM.replace("{runtime}", RUNTIME)},
        {"role": "user", "content": user},
    ]
    if previous_reply and feedback:
        # Only the latest attempt is resent, which bounds tokens per retry.
        messages += [
            {"role": "assistant", "content": previous_reply},
            {"role": "user", "content": (
                "That module failed. Fix it and reply in the same format with the full module.\n\n"
                + feedback[:FEEDBACK_CHARS]
                + (
                    "\n\nEarlier attempts also failed with these; do not reintroduce them:\n- "
                    + "\n- ".join(earlier)
                    if earlier else ""
                )
            )},
        ]
    response = assistant._complete(
        litellm, settings.llm_model, messages, assistant._api_key(settings),
        with_tools=False, max_tokens=4000,
    )
    content = response.choices[0].message.content if response.choices else None
    return content or ""


def parse_reply(reply: str) -> tuple[str | None, str | None]:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.DOTALL)
    code = blocks[0] if len(blocks) == 1 else None
    summary = re.search(r"SUMMARY:\s*(.+)", reply)
    return (summary.group(1).strip()[:500] if summary else None), code


# ---- API reference -----------------------------------------------------------
def api_reference(adapter_id: int, dataset: Dataset, model: str) -> str | None:
    """Run (or reuse) the probe for this adapter and render it for the prompt.

    Found by run name so a restart reuses the probe instead of queueing another.
    A failed probe is not fatal: the agent then writes from memory.
    """
    from automl.training import probe

    study_id = sandbox_study(dataset.id)
    name = f"adapter{adapter_id}-probe"
    with session() as s:
        run = s.exec(select(Run).where(Run.study_id == study_id, Run.name == name)).first()
        if run is None:
            run = Run(
                study_id=study_id, name=name, model=model, position=0, state=RunState.queued,
                config_json=Run.dumps({
                    "engine": generated.ENGINE, "family": generated.FAMILY,
                    "task": "object_detection", "train_args": {},
                    "probe": {"model": model}, "adapter_id": adapter_id,
                }),
            )
            s.add(run)
            s.commit()
            s.refresh(run)
        run_id = run.id
    run = wait_for_run(run_id)
    if run.state is not RunState.succeeded:
        log.warning("probe run %s for adapter %s did not succeed", run_id, adapter_id)
        return None
    try:
        return probe.render(json.loads((run.dir() / "probe.json").read_text()))
    except (OSError, json.JSONDecodeError):
        return None


# ---- smoke tests -------------------------------------------------------------
def sandbox_study(dataset_id: int) -> int:
    from automl.api.service import SANDBOX_STUDY

    with session() as s:
        study = s.exec(
            select(Study).where(Study.name == SANDBOX_STUDY, Study.dataset_id == dataset_id)
        ).first()
        if study is None:
            study = Study(name=SANDBOX_STUDY, dataset_id=dataset_id, status=StudyStatus.pending)
            s.add(study)
            s.commit()
            s.refresh(study)
        return study.id


def _queue_smoke(adapter_id, number, dataset, model, rel, sha, weights_file) -> int:
    study_id = sandbox_study(dataset.id)
    with session() as s:
        run = Run(
            study_id=study_id,
            name=f"adapter{adapter_id}-try{number}",
            model=model,
            position=0,
            state=RunState.queued,
            config_json=Run.dumps({
                "engine": generated.ENGINE,
                "family": generated.FAMILY,
                "task": "object_detection",
                "pretrained": bool(weights_file),
                "train_args": {**SMOKE_ARGS, "pretrained": bool(weights_file)},
                "adapter": {"path": rel, "sha256": sha, "weights": weights_file},
                "smoke": SMOKE_LIMITS,
                "adapter_id": adapter_id,
            }),
        )
        s.add(run)
        study = s.get(Study, study_id)
        study.status = StudyStatus.pending
        s.add(study)
        s.commit()
        s.refresh(run)
        return run.id


def wait_for_run(run_id: int) -> Run:
    """Block until the scheduler moves the smoke run to a terminal state."""
    while True:
        with session() as s:
            run = s.get(Run, run_id)
            if run is None:
                raise RuntimeError(f"smoke run {run_id} disappeared")
            if run.state.terminal:
                s.expunge(run)
                return run
        time.sleep(POLL_SECONDS)


def smoke_verdict(run: Run) -> tuple[bool, str]:
    """Pass only if the run finished and wrote results the UI can use."""
    if run.state is RunState.cancelled:
        return False, "The smoke test was cancelled by an operator."
    if run.state is not RunState.succeeded:
        tail = ""
        if run.log_path.exists():
            lines = run.log_path.read_text(errors="replace").splitlines()
            tail = "\n".join(lines[-LOG_TAIL_LINES:])
        return False, f"The 1-epoch smoke test failed.\nError: {run.error or 'unknown'}\nLog tail:\n{tail}"
    try:
        summary = json.loads(run.summary_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False, "The smoke test finished without a readable summary.json."
    value = (summary.get("metrics") or {}).get("map50_95")
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return False, "Evaluation produced no mAP50-95; check the eval-mode output format."
    epochs = []
    if run.events_path.exists():
        for line in run.events_path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("kind") == "epoch":
                epochs.append(event)
    losses = (epochs[-1].get("losses") if epochs else None) or {}
    if not losses or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in losses.values()):
        return False, "Training reported no finite losses; train mode must return a dict of loss tensors."
    return True, ""
