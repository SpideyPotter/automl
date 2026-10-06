"""The v2 study assistant: natural language over the analysis tools.

The division of labour is the whole design. Every number comes from
idts.analysis.tools, which reads the database and the run files. The model may
describe, compare and explain those numbers, and may answer architectural
background from the curated corpus, but it is told never to produce a figure
about this study that a tool did not return.

Tool calls are reported back to the caller so the UI can show which numbers
were actually looked up. In a scientific tool, an answer you cannot audit is
worth very little.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from idts.analysis import corpus, report as report_mod, tools
from idts.core.config import get_settings

log = logging.getLogger("idts.assistant")

# Five tool-calling rounds. The whole conversation is resent each round, so
# with ~1000 tokens of fixed overhead this leaves roughly 2800 tokens for tool
# results inside Groq's 8000/minute free tier. Running out triggers one final
# completion with tools withheld rather than failing the question.
MAX_STEPS = 5
RATE_LIMIT_RETRIES = 3


class AssistantUnavailable(RuntimeError):
    """No API key, or the provider rejected the request."""


# study_id is injected server-side, never taken from the model, so a question
# cannot reach another study's data.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_leaderboard",
            "description": "Experiments ranked by mAP50-95, with cost and epoch columns.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "study_state",
            "description": "How many experiments exist, their states, and any failures with the error.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dataset_profile",
            "description": "Dataset: classes, image and box counts, imbalance, box sizes, warnings.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "per_class_ap",
            "description": "Per-class precision, recall, AP50 and AP50-95 with instance counts, for one run.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "integer"}},
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_metric_curve",
            "description": "Per-epoch history. metric: map50_95, map50, precision, recall, box_loss.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "integer"},
                    "metric": {"type": "string", "default": "map50_95"},
                },
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convergence",
            "description": "Did the run plateau, keep improving, or overfit; best epoch and tail gain.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "integer"}},
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_runs",
            "description": "Two runs: metric deltas, differing training args, per-class movement.",
            "parameters": {
                "type": "object",
                "properties": {"run_a": {"type": "integer"}, "run_b": {"type": "integer"}},
                "required": ["run_a", "run_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolved_args",
            "description": "The fully resolved Ultralytics training arguments actually used for one run.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "integer"}},
                "required": ["run_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "yolo_background",
            "description": (
                "Reference background on YOLO families (yolov8, yolo11, yolo12, yolo26, "
                "rtdetr) and training levers (scales, imgsz, mosaic, batch, metrics, "
                "imbalance, pretrained). Background only - not measured here."
            ),
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "study_report",
            "description": "Computed report: headline, findings, cautions, suggested next runs.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM = """You are the analysis assistant in IDTS, a YOLO training service, answering about one study.

Rules:
1. Never state a number about this study unless a tool returned it. Call a tool for every figure. If no tool provides it, say it is not available; never estimate.
2. Call tools before answering anything about results.
3. For "which model", "why", or "what should I do" questions, call study_report first. It already contains the correct comparative findings - the winner, the accuracy-versus-compute trade-off, convergence, weak classes - computed from the data. Prefer its conclusions to deriving your own.
4. Do not redo comparisons the tools already made. The leaderboard carries map_per_gflop; study_report names the most accurate and the most efficient run. Lower GFLOPs means cheaper: check the direction before describing it.
5. For architecture or training background, call yolo_background, and say that it is background rather than something measured in this study.
6. Separate measurement from inference. "yolo11n reached 0.763" is measured; "yolo11n is the better architecture" is an inference from a short run and needs that qualification.
7. If convergence says runs were still improving, the ranking reflects learning speed within the epoch budget, not model quality. Say so.
8. Read per-class AP against instance counts before calling a class hard: few examples is a data problem, not a model one.
9. Answer in at most 150 words of prose, not tables. Quote only the figures that support your point. No preamble, no restating the question."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    ok: bool = True
    error: str | None = None


@dataclass
class Answer:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    steps: int = 0


def available() -> tuple[bool, str]:
    """Whether the assistant can run, and why not if it cannot."""
    settings = get_settings()
    if not settings.llm_model:
        return False, "IDTS_LLM_MODEL is not set"
    if not _api_key(settings):
        provider = settings.llm_model.split("/")[0]
        return False, (
            f"no API key for provider {provider!r}. Add IDTS_LLM_API_KEY=... to "
            f"IDTS/.env (or the provider's own variable, e.g. {provider.upper()}_API_KEY)."
        )
    try:
        import litellm  # noqa: F401
    except ImportError:
        return False, "litellm is not installed: uv sync --extra llm"
    return True, "ready"


def _api_key(settings) -> str | None:
    if settings.llm_api_key:
        return settings.llm_api_key
    # Fall back to whatever the provider itself expects.
    provider = (settings.llm_model or "").split("/")[0].upper()
    for var in (
        f"{provider}_API_KEY",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
    ):
        if os.environ.get(var):
            return os.environ[var]
    return None


MAX_CURVE_POINTS = 24


def _downsample(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Long curves are resent on every subsequent step, so bound their size.

    Keeps the shape and always keeps the final point, which is what the
    convergence question turns on.
    """
    if len(points) <= MAX_CURVE_POINTS:
        return points
    step = len(points) / MAX_CURVE_POINTS
    picked = [points[int(i * step)] for i in range(MAX_CURVE_POINTS)]
    if picked[-1] is not points[-1]:
        picked[-1] = points[-1]
    return picked


def _run_tool(name: str, args: dict[str, Any], study_id: int) -> Any:
    """Dispatch a tool call, injecting study_id so scope cannot be escaped."""
    if name == "yolo_background":
        return corpus.lookup(args.get("topic"))
    if name == "study_report":
        rep = report_mod.build(study_id)
        return {
            "findings": [
                {"kind": f.kind, "title": f.title, "detail": f.detail} for f in rep.findings
            ],
            "leaderboard": rep.leaderboard,
        }
    if name == "convergence":
        c = tools.convergence(int(args["run_id"]))
        return {
            "run_id": c.run_id,
            "epochs": c.epochs,
            "verdict": c.verdict,
            "detail": c.detail,
            "best_epoch": c.best_epoch,
            "best_value": c.best_value,
            "final_value": c.final_value,
            "epochs_past_best": c.epochs_past_best,
            "tail_gain": c.tail_gain,
            "notes": c.notes,
        }
    if name in ("get_leaderboard", "study_state", "dataset_profile"):
        return tools.TOOLS[name](study_id)
    if name in ("per_class_ap", "resolved_args"):
        return tools.TOOLS[name](int(args["run_id"]))
    if name == "get_metric_curve":
        return _downsample(
            tools.get_metric_curve(int(args["run_id"]), args.get("metric", "map50_95"))
        )
    if name == "compare_runs":
        return tools.compare_runs(int(args["run_a"]), int(args["run_b"]))
    raise ValueError(f"unknown tool {name!r}")


def _run_ids(study_id: int) -> list[int]:
    return [r["run_id"] for r in tools.get_leaderboard(study_id)]


def _retry_after(message: str) -> float | None:
    """Groq reports the exact wait in its rate-limit message."""
    m = re.search(r"try again in ([0-9.]+)s", message)
    return min(float(m.group(1)) + 0.4, 30.0) if m else None


def _complete(
    litellm,
    model: str,
    messages: list[dict[str, Any]],
    key: str | None,
    with_tools: bool = True,
):
    """One completion, retrying a rate limit rather than losing the question.

    Groq's free tier is 8000 tokens/minute and the whole conversation is resent
    on every tool-calling step, so a multi-step answer can trip the limit even
    when no single request is large.
    """
    last: Exception | None = None
    for attempt in range(RATE_LIMIT_RETRIES):
        try:
            kwargs: dict[str, Any] = dict(
                model=model, messages=messages, api_key=key, temperature=0.2, timeout=90
            )
            if with_tools:
                kwargs["tools"] = TOOL_SCHEMAS
            return litellm.completion(**kwargs)
        except Exception as exc:
            last = exc
            text = str(exc)
            if "rate limit" not in text.lower() and "ratelimit" not in type(exc).__name__.lower():
                raise AssistantUnavailable(f"{type(exc).__name__}: {text}") from exc
            wait = _retry_after(text) or (2.0 * (attempt + 1))
            log.warning("rate limited, waiting %.1fs (attempt %d)", wait, attempt + 1)
            time.sleep(wait)
    raise AssistantUnavailable(
        f"rate limited by the provider after {RATE_LIMIT_RETRIES} attempts: {last}"
    )


def ask(study_id: int, question: str, history: list[dict[str, str]] | None = None) -> Answer:
    """Answer a question about one study, calling tools for every figure."""
    ok, why = available()
    if not ok:
        raise AssistantUnavailable(why)

    import litellm

    settings = get_settings()
    model = settings.llm_model
    key = _api_key(settings)

    context = (
        f"You are answering about study {study_id}. "
        f"Run ids in this study: {_run_ids(study_id) or 'none finished yet'}."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "system", "content": context},
    ]
    for turn in history or []:
        role = turn.get("role")
        if role in ("user", "assistant") and turn.get("content"):
            messages.append({"role": role, "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    made: list[ToolCall] = []
    for step in range(MAX_STEPS):
        response = _complete(litellm, model, messages, key)

        choice = response.choices[0].message
        calls = getattr(choice, "tool_calls", None) or []
        if not calls:
            return Answer(
                text=(choice.content or "").strip(),
                tool_calls=made,
                model=model,
                steps=step + 1,
            )

        messages.append(choice.model_dump() if hasattr(choice, "model_dump") else dict(choice))
        for call in calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            record = ToolCall(name=name, arguments=args)
            try:
                result = _run_tool(name, args, study_id)
                payload = json.dumps(result, default=str)
            except Exception as exc:
                record.ok = False
                record.error = str(exc)
                payload = json.dumps({"error": str(exc)})
                log.warning("tool %s failed: %s", name, exc)
            made.append(record)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": payload,
                }
            )

    # Budget exhausted. Ask once more with tools withheld so the model must
    # answer from what it already gathered - far more useful than giving up,
    # and it still cannot invent figures because the tool results are the only
    # study data in the conversation.
    messages.append(
        {
            "role": "user",
            "content": (
                "Answer now, in at most 150 words of prose, using only the tool results "
                "already in this conversation. No tables. Do not request more tools. "
                "If something you need is missing, say so in one clause."
            ),
        }
    )
    final = _complete(litellm, model, messages, key, with_tools=False)
    text = (final.choices[0].message.content or "").strip()
    return Answer(
        text=text or "I could not reach a conclusion from the data I looked up.",
        tool_calls=made,
        model=model,
        steps=MAX_STEPS,
    )


def list_models() -> list[dict[str, Any]]:
    """Ask the provider which models the key can actually use.

    litellm's static registry lags behind what providers serve, and it only
    knows a fraction of Groq's catalogue - so for choosing a model, the
    provider's own endpoint is the only reliable source.
    """
    settings = get_settings()
    key = _api_key(settings)
    if not key:
        raise AssistantUnavailable("no API key configured")
    provider = (settings.llm_model or "").split("/")[0]
    base = {
        "groq": "https://api.groq.com/openai/v1/models",
        "openai": "https://api.openai.com/v1/models",
        "xai": "https://api.x.ai/v1/models",
    }.get(provider)
    if not base:
        raise AssistantUnavailable(f"listing models is not supported for provider {provider!r}")

    import httpx

    try:
        r = httpx.get(base, headers={"Authorization": f"Bearer {key}"}, timeout=30)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise AssistantUnavailable(f"{provider} model list failed: {exc}") from exc
    return [
        {"id": f"{provider}/{m.get('id')}", "raw": m.get("id")}
        for m in r.json().get("data", [])
    ]
