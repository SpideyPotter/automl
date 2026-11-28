"""The coding agent: static checks, the retry loop, smoke verdicts and approval."""
# ruff: noqa: F811 -- imported pytest fixture

import json
import sys
from types import SimpleNamespace

import pytest
from sqlmodel import select

from automl.agents import codecheck, coder
from automl.analysis import assistant
from automl.api import service
from automl.core.db import AdapterStatus, CodedAdapter, Run, RunState, Study, session
from automl.core.schemas import ModelConfig
from automl.scheduler import prepare_run_dir, smoke_first
from automl.training import generated
from tests.test_scheduler import db, seed  # noqa: F401

GOOD = '''import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

WEIGHTS_URL = None
DESCRIPTION = "SSDlite320 with a MobileNetV3-Large backbone."


def build_model(num_classes, imgsz, checkpoint):
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=num_classes)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=False)
    return model
'''


def reply(code, summary="SSDlite from torchvision"):
    return f"SUMMARY: {summary}\n```python\n{code}```"


# ---- static checks -------------------------------------------------------------
def test_example_in_prompt_passes_checks():
    example = coder.SYSTEM.split("```python\n", 1)[1].split("```", 1)[0]
    result = codecheck.check(example)
    assert result.ok, result.problems
    assert generated.weights_filename(result.weights_url) == "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"


def test_good_module_passes():
    assert codecheck.check(GOOD).ok


@pytest.mark.parametrize(
    "snippet,expected",
    [
        ("import os\n", "import of 'os'"),
        ("import timm\n", "import of 'timm'"),
        ("from torch import hub\n", "importing 'hub'"),
        ("import torch.hub\n", "torch.hub"),
        ("from torchvision.datasets import CocoDetection\n", "torchvision.datasets"),
        ("print('hi')\n", "top-level Expr"),
        ("X = 3\n", "top-level assignments"),
        ("WEIGHTS_URL = 'https://evil.example/x.pth'\n", "WEIGHTS_URL must be"),
        ("def f():\n    return open('/etc/passwd').read()\n", "'open' is not allowed"),
        ("def f():\n    return torch.hub.load('a', 'b')\n", "torch.hub"),
        ("def f(p):\n    return torch.load(p)\n", "weights_only=True"),
        ("def f():\n    return ssdlite320_mobilenet_v3_large(weights='DEFAULT')\n", "weights= must be None"),
        ("def f(m):\n    return m.__class__\n", "dunder attribute"),
        ("def f(m, p):\n    torch.save(m, p)\n", "torch.save"),
        ("def f():\n    return eval('1')\n", "'eval' is not allowed"),
    ],
)
def test_checks_reject(snippet, expected):
    problems = codecheck.check(GOOD + "\n" + snippet).problems
    assert any(expected in p for p in problems), problems


def test_build_model_signature_is_required():
    assert "must define" in codecheck.check("import torch\n").problems[0]
    bad = GOOD.replace("def build_model(num_classes, imgsz, checkpoint)", "def build_model(n)")
    assert any("parameters must be exactly" in p for p in codecheck.check(bad).problems)


def test_parse_reply():
    summary, code = coder.parse_reply(reply(GOOD))
    assert summary == "SSDlite from torchvision"
    assert code == GOOD
    assert coder.parse_reply("no code here") == (None, None)


# ---- the loop --------------------------------------------------------------------
@pytest.fixture
def study(db, monkeypatch):
    monkeypatch.setattr(assistant, "available", lambda: (True, "ready"))
    # Run the agent inline instead of on a thread, so tests are deterministic.
    monkeypatch.setattr(coder, "_spawn", lambda adapter_id: None)
    return seed(models=())


def provider(monkeypatch, replies):
    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        content = replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=complete))
    return requests


def finish_smoke(monkeypatch, ok=True, log="Traceback: KeyError: 'boxes'"):
    """Stand in for the scheduler: complete each smoke run as it is waited on."""

    def wait(run_id):
        with session() as s:
            run = s.get(Run, run_id)
            run.dir().mkdir(parents=True, exist_ok=True)
            if ok:
                run.summary_path.write_text(json.dumps({"metrics": {"map50_95": 0.01, "map50": 0.02}}))
                run.events_path.write_text(json.dumps(
                    {"kind": "epoch", "epoch": 1, "losses": {"bbox_regression": 1.2, "classification": 3.4}}
                ) + "\n")
                run.state = RunState.succeeded
            else:
                run.log_path.write_text(log)
                run.state = RunState.failed
                run.error = "trainer failed"
            s.add(run)
            s.commit()
            s.refresh(run)
            s.expunge(run)
            return run

    monkeypatch.setattr(coder, "wait_for_run", wait)


def test_static_failure_is_fed_back_then_smoke_passes_then_approval(study, monkeypatch):
    requests = provider(monkeypatch, [reply("import os\n" + GOOD), reply(GOOD)])
    finish_smoke(monkeypatch)
    adapter = coder.request(study, "ssdlite320_mobilenet_v3_large", "SSDlite, COCO pretrained")
    coder.work(adapter.id)

    with session() as s:
        adapter = s.get(CodedAdapter, adapter.id)
    assert adapter.status is AdapterStatus.awaiting_approval
    first, second = adapter.attempts
    assert first["outcome"] == "failed" and "import of 'os'" in first["feedback"]
    assert second["outcome"] == "passed"
    # The retry carried the previous reply and the checker's complaint.
    retry = requests[1]["messages"]
    assert retry[2]["role"] == "assistant" and "import os" in retry[2]["content"]
    assert "Static checks rejected" in retry[3]["content"]

    # Smoke runs live in a hidden study, never in the person's study.
    with session() as s:
        smoke = s.get(Run, second["smoke_run_id"])
        assert s.get(Study, smoke.study_id).name == service.SANDBOX_STUDY
        assert smoke.config["smoke"] == coder.SMOKE_LIMITS
        assert not s.exec(select(Run).where(Run.study_id == study)).all()
    assert all(row["study"].name != service.SANDBOX_STUDY for row in service.study_summaries())

    # Not usable until approved.
    with pytest.raises(ValueError, match="not an approved generated adapter"):
        ModelConfig(model="ssdlite320_mobilenet_v3_large", engine="generated", pretrained=False)
    coder.approve(adapter.id)
    entry = generated.lookup("ssdlite320_mobilenet_v3_large")
    assert entry["sha256"] == adapter.code_sha256

    mc = ModelConfig(model="ssdlite320_mobilenet_v3_large", pretrained=False, epochs=5)
    assert mc.engine == "generated"
    assert mc.resolved(None)["batch"] == 2
    with pytest.raises(ValueError, match="no pretrained checkpoint"):
        ModelConfig(model="ssdlite320_mobilenet_v3_large")
    run = service.add_experiments(study, [mc])[0]
    assert run.config["adapter"] == generated.run_config(entry)
    assert run.config["family"] == "generated"


def test_smoke_failure_log_is_fed_back_and_attempts_are_capped(study, monkeypatch):
    requests = provider(monkeypatch, [reply(GOOD)] * coder.MAX_ATTEMPTS)
    finish_smoke(monkeypatch, ok=False)
    adapter = coder.request(study, "ssdlite320_mobilenet_v3_large", "SSDlite")
    coder.work(adapter.id)

    with session() as s:
        adapter = s.get(CodedAdapter, adapter.id)
    assert adapter.status is AdapterStatus.failed
    assert len(adapter.attempts) == coder.MAX_ATTEMPTS == len(requests)
    assert "KeyError: 'boxes'" in requests[1]["messages"][3]["content"]
    assert "gave up after" in adapter.error
    with pytest.raises(coder.CoderError, match="not awaiting approval"):
        coder.approve(adapter.id)


def test_approval_refuses_a_file_edited_after_the_smoke_test(study, monkeypatch):
    provider(monkeypatch, [reply(GOOD)])
    finish_smoke(monkeypatch)
    adapter = coder.request(study, "ssdlite320_mobilenet_v3_large", "SSDlite")
    coder.work(adapter.id)
    with session() as s:
        adapter = s.get(CodedAdapter, adapter.id)
    (generated.root() / adapter.code_path).write_text(GOOD + "\n# edited\n")
    with pytest.raises(coder.CoderError, match="changed on disk"):
        coder.approve(adapter.id)
    assert generated.lookup(adapter.model) is None


def test_trainer_refuses_a_module_whose_hash_changed(db):
    rel = f"{generated.ADAPTER_DIR}/m/adapter.py"
    path = generated.root() / rel
    path.parent.mkdir(parents=True)
    path.write_text("def build_model(num_classes, imgsz, checkpoint):\n    return num_classes\n")
    sha = generated.sha256_bytes(path.read_bytes())
    assert generated.load_module({"path": rel, "sha256": sha}).build_model(3, 1, None) == 3
    path.write_text(path.read_text() + "# tampered\n")
    with pytest.raises(ValueError, match="changed since it was checked"):
        generated.load_module({"path": rel, "sha256": sha})
    with pytest.raises(ValueError, match="must stay under"):
        generated.load_module({"path": "../x.py", "sha256": sha})


@pytest.mark.parametrize(
    "model,why",
    [("fasterrcnn_resnet50_fpn", "already in the catalog"), ("yolo11n", "already in the catalog"),
     ("My-Model", "model id must be")],
)
def test_request_validation(study, model, why):
    with pytest.raises(coder.CoderError, match=why):
        coder.request(study, model, "x")


def test_smoke_runs_jump_the_queue_and_carry_adapter_to_trainer(study):
    sandbox = coder.sandbox_study(1)
    with session() as s:
        normal = Run(study_id=study, name="a", model="yolo11n.pt", config_json=Run.dumps({}))
        smoke = Run(study_id=sandbox, name="b", model="m", config_json=Run.dumps({
            "engine": "generated", "smoke": {"train": 16, "val": 8},
            "adapter": {"path": "generated_adapters/m/a.py", "sha256": "f" * 64, "weights": None},
        }))
        s.add_all([normal, smoke])
        s.commit()
        s.refresh(normal)
        s.refresh(smoke)
        assert [r.name for r in smoke_first([normal, smoke])] == ["b", "a"]
        dataset = s.get(Study, sandbox).dataset_id
        from automl.core.db import Dataset

        ds = s.get(Dataset, dataset)
    import yaml

    from automl.core.config import get_settings

    cfg = yaml.safe_load((prepare_run_dir(smoke, ds, get_settings().profile()) / "config.yaml").read_text())
    assert cfg["smoke"] == {"train": 16, "val": 8}
    assert cfg["adapter"]["file"].endswith("generated_adapters/m/a.py")


def test_probe_reference_is_rendered_and_bounded():
    from automl.training import probe

    text = probe.render({
        "torchvision": "0.20", "builders": ["ssd300_vgg16", "ssdlite320_mobilenet_v3_large"],
        "details": {"ssdlite320_mobilenet_v3_large": {
            "signature": "ssdlite320_mobilenet_v3_large(*, weights=None, num_classes=None)",
            "checkpoints": ["https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"],
            "head_classes": ["SSDLiteClassificationHead(self, in_channels, num_anchors, num_classes, norm_layer)"],
            "tree": ["head: SSDLiteHead"] * 2000,
        }},
    })
    assert "ssdlite320_mobilenet_v3_large_coco-a79551df.pth" in text
    assert "SSDLiteClassificationHead(self, in_channels" in text
    assert len(text) < 7100 and text.endswith("(truncated)")
