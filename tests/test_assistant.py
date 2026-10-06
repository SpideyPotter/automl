"""The assistant's wiring, tested without a provider.

What matters here is the boundary: tools are scoped to the study, every figure
has to come from a tool, and a missing key degrades cleanly instead of
crashing. The model's prose is not testable, so it is not asserted.
"""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from idts.analysis import assistant, corpus
from idts.core.db import Run, RunState, session
from tests.test_scheduler import db, seed  # noqa: F401


class TestAvailability:
    def test_missing_key_is_reported_not_raised(self, db, monkeypatch):
        # An env var overrides .env in pydantic-settings, and setting it empty
        # is the only way to simulate "no key" while a real .env exists.
        monkeypatch.setenv("IDTS_LLM_API_KEY", "")
        for var in ("GROQ_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                    "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        import idts.core.config as config

        config.get_settings.cache_clear()
        ok, why = assistant.available()
        assert ok is False
        assert "api key" in why.lower()
        config.get_settings.cache_clear()

    def test_ask_raises_a_typed_error_without_a_key(self, db, monkeypatch):
        monkeypatch.setenv("IDTS_LLM_API_KEY", "")
        for var in ("GROQ_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                    "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        import idts.core.config as config

        config.get_settings.cache_clear()
        with pytest.raises(assistant.AssistantUnavailable):
            assistant.ask(1, "which model won?")
        config.get_settings.cache_clear()


class TestToolSchemas:
    def test_every_schema_maps_to_a_dispatchable_tool(self, db):
        """A schema the model can call but the server cannot dispatch would
        fail only at runtime, inside a paid request."""
        seed()
        for schema in assistant.TOOL_SCHEMAS:
            name = schema["function"]["name"]
            args = {}
            props = schema["function"]["parameters"].get("properties", {})
            for key in schema["function"]["parameters"].get("required", []):
                args[key] = 1 if props.get(key, {}).get("type") == "integer" else "map50_95"
            try:
                assistant._run_tool(name, args, 1)
            except ValueError as exc:
                if "unknown tool" in str(exc):
                    pytest.fail(f"schema {name!r} has no dispatch branch")

    def test_no_schema_accepts_a_study_id(self):
        """study_id is injected server-side; exposing it would let a question
        reach another study's data."""
        for schema in assistant.TOOL_SCHEMAS:
            props = schema["function"]["parameters"].get("properties", {})
            assert "study_id" not in props, schema["function"]["name"]

    def test_dispatch_rejects_an_unknown_tool(self, db):
        seed()
        with pytest.raises(ValueError, match="unknown tool"):
            assistant._run_tool("rm_rf", {}, 1)

    def test_every_schema_has_a_description(self):
        for schema in assistant.TOOL_SCHEMAS:
            fn = schema["function"]
            assert fn.get("description"), fn["name"]


class TestScoping:
    def test_tools_only_see_the_study_they_were_given(self, db):
        """Two studies exist; a call scoped to one must not return the other."""
        s1 = seed(models=("a.pt",))
        s2 = seed(models=("b.pt",))
        with session() as s:
            for run in s.exec(select(Run)).all():
                run.state = RunState.succeeded
                run.map50_95 = 0.5 if run.study_id == s1 else 0.9
                s.add(run)
            s.commit()

        board1 = assistant._run_tool("get_leaderboard", {}, s1)
        board2 = assistant._run_tool("get_leaderboard", {}, s2)
        assert [r["map50_95"] for r in board1] == [0.5]
        assert [r["map50_95"] for r in board2] == [0.9]

    def test_results_are_json_serialisable(self, db):
        """Tool output is serialised into the conversation, so a value that
        cannot be encoded breaks the request."""
        study_id = seed()
        with session() as s:
            run = s.exec(select(Run)).first()
            run.state = RunState.succeeded
            run.map50_95 = 0.5
            run.dir().mkdir(parents=True, exist_ok=True)
            run.events_path.write_text(
                json.dumps({"kind": "epoch", "epoch": 1, "map50_95": 0.5}) + "\n"
            )
            s.add(run)
            s.commit()
            run_id = run.id
        for name, args in (
            ("get_leaderboard", {}),
            ("study_state", {}),
            ("dataset_profile", {}),
            ("study_report", {}),
            ("convergence", {"run_id": run_id}),
            ("get_metric_curve", {"run_id": run_id}),
            ("per_class_ap", {"run_id": run_id}),
            ("resolved_args", {"run_id": run_id}),
        ):
            json.dumps(assistant._run_tool(name, args, study_id), default=str)


class TestPrompt:
    def test_the_prompt_forbids_inventing_numbers(self):
        assert "never state a number" in assistant.SYSTEM.lower()

    def test_the_prompt_separates_background_from_measurement(self):
        low = assistant.SYSTEM.lower()
        assert "background" in low and "measurement" in low

    def test_the_prompt_warns_about_under_training(self):
        low = assistant.SYSTEM.lower()
        assert "still improving" in low and "learning speed" in low

    def test_the_prompt_defers_comparisons_to_the_report(self):
        """The model got a GFLOPs comparison backwards while quoting the right
        numbers, so it is told to use the computed findings instead."""
        low = assistant.SYSTEM.lower()
        assert "study_report" in low
        assert "lower gflops means cheaper" in low

    def test_the_corpus_is_small_enough_to_inline(self):
        """The reason there is no vector store: it fits in the prompt."""
        text = corpus.as_prompt()
        assert len(text) < 8000, f"corpus grew to {len(text)} chars; revisit retrieval"
        assert "yolo11" in text and "rtdetr" in text


class TestTokenBudget:
    def test_the_corpus_is_not_pinned_into_the_prompt(self):
        """It was, and cost ~800 tokens on every tool-calling step, which
        exhausted Groq's 8000/min free tier on overhead alone. It is a tool now.
        """
        from idts.analysis import corpus

        assert "C2f" not in assistant.SYSTEM, "corpus text leaked back into the prompt"
        assert any(
            s["function"]["name"] == "yolo_background" for s in assistant.TOOL_SCHEMAS
        )
        assert len(assistant.SYSTEM) < 2000, (
            f"system prompt is {len(assistant.SYSTEM)} chars and is resent every step"
        )
        assert corpus.lookup("yolo11"), "the corpus must still be reachable as a tool"

    def test_fixed_overhead_leaves_room_for_tool_results(self):
        """The conversation is resent every step, so fixed overhead is paid
        MAX_STEPS times. Groq's free tier is 8000 tokens/minute and tool
        results need their share of it."""
        import json as _json

        TPM = 8000
        RESULTS_BUDGET = 2500
        per_step = len(assistant.SYSTEM) // 4 + len(_json.dumps(assistant.TOOL_SCHEMAS)) // 4
        total = per_step * assistant.MAX_STEPS
        assert total + RESULTS_BUDGET < TPM, (
            f"~{per_step} tokens/step x {assistant.MAX_STEPS} steps = {total}, "
            f"leaving under {RESULTS_BUDGET} for tool results within {TPM}/min"
        )

    def test_long_curves_are_downsampled_but_keep_the_last_point(self):
        """Curves are resent on every later step. The final point is what the
        convergence question turns on, so it must survive."""
        points = [{"epoch": i, "value": i / 100} for i in range(1, 201)]
        out = assistant._downsample(points)
        assert len(out) <= assistant.MAX_CURVE_POINTS
        assert out[-1] == points[-1]
        assert out[0] == points[0]

    def test_short_curves_are_left_alone(self):
        points = [{"epoch": i, "value": 0.1} for i in range(1, 6)]
        assert assistant._downsample(points) == points


class TestBackgroundTool:
    def test_a_family_lookup_returns_prose(self, db):
        seed()
        out = assistant._run_tool("yolo_background", {"topic": "yolo11"}, 1)
        assert "C3k2" in " ".join(out.values())

    def test_a_training_lever_lookup_works(self, db):
        seed()
        out = assistant._run_tool("yolo_background", {"topic": "imgsz"}, 1)
        assert "small objects" in " ".join(out.values()).lower()

    def test_an_unknown_topic_says_so_rather_than_guessing(self, db):
        seed()
        out = assistant._run_tool("yolo_background", {"topic": "quantum detection"}, 1)
        assert "no background entry" in " ".join(out.values()).lower()


class TestRateLimit:
    def test_the_wait_is_parsed_from_the_provider_message(self):
        msg = "RateLimitError: Limit 8000, Used 5910. Please try again in 3.7125s."
        wait = assistant._retry_after(msg)
        assert wait is not None and 3.7 < wait < 5.0

    def test_an_unparseable_message_falls_back(self):
        assert assistant._retry_after("rate limited, slow down") is None

    def test_the_wait_is_capped(self):
        assert assistant._retry_after("try again in 9999s") <= 30.0
