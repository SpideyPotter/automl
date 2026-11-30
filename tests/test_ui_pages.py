"""The web pages' shared words, failure groups, chart, samples and retry."""
# ruff: noqa: F811 -- imported pytest fixture

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from automl.api import service
from automl.api.app import app
from automl.core.db import Dataset, DatasetStatus, Run, RunState, session
from automl.web import view
from tests.test_scheduler import db, seed  # noqa: F401

QUOTA = 'submit failed: could not create pod: {"message":"pods \\"automl-trainer\\" is forbidden: exceeded quota"}'


@pytest.fixture
def fake_scheduler(monkeypatch):
    monkeypatch.setattr("automl.api.app.scheduler", SimpleNamespace(
        last_capacity=None, last_error=None, backend=SimpleNamespace(name="local"),
        profile=SimpleNamespace(concurrency=1), queue_positions=dict))


def _runs(study, specs):
    with session() as s:
        for i, (state, error, mapv, gflops) in enumerate(specs):
            s.add(Run(study_id=study, name=f"m-{i}", model="yolo11n.pt", position=10 + i, state=state,
                      error=error, map50_95=mapv, gflops=gflops,
                      config_json=Run.dumps({"train_args": {"epochs": 3}})))
        s.commit()


# ---- words ---------------------------------------------------------------------
def test_one_vocabulary_for_states():
    assert view.run_word("succeeded") == "Finished" and view.run_word(RunState.queued) == "Waiting"
    assert view.run_tone("failed") == "bad"
    assert view.dataset_word(DatasetStatus.fetching) == ("Downloading", "wait")


@pytest.mark.parametrize("ds,counts,goal,phase", [
    ("failed", {}, None, "Dataset needs attention"),
    ("fetching", {}, None, "Preparing dataset"),
    ("ready", {"running": 1, "succeeded": 2}, None, "Training"),
    ("ready", {"queued": 1}, None, "Waiting for the GPU"),
    ("ready", {}, {"status": "ready"}, "Plan ready to review"),
    ("ready", {}, None, "No experiments yet"),
    ("ready", {"succeeded": 1, "failed": 3}, None, "Finished"),
    ("ready", {"failed": 3}, None, "Failed"),
])
def test_study_phase(ds, counts, goal, phase):
    assert view.study_phase(SimpleNamespace(status=ds), [], goal, counts)[0] == phase


@pytest.mark.parametrize("url,name", [
    ("https://universe.roboflow.com/binu/drone-ovp18/dataset/5", "drone-ovp18 v5"),
    ("https://universe.roboflow.com/m/military/dataset/2396?queryText=&pageSize=100", "military v2396"),
    ("https://universe.roboflow.com/a/cash-counter", "cash-counter"),
    ("https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8", "Pothole-detection-Yolov8"),
    ("https://github.com/x/releases/download/v0/African-wildlife.zip", "African-wildlife"),
])
def test_dataset_names(url, name):
    assert view.dataset_name(SimpleNamespace(url=url, id=1)) == name


def test_dataset_problems_say_what_to_do():
    msg, hint = view.dataset_problem("RuntimeError: Version number 1 is not found.")
    assert "no such version" in msg and "/dataset/" in hint
    assert view.dataset_problem("DatasetError: could not locate a val image directory")[0].startswith("The export has no validation")
    assert view.dataset_problem("ValueError: something odd") == ("something odd", None)


# ---- failures and retry -----------------------------------------------------------
def test_failures_group_by_cause_and_retry_once(db):
    study = seed(models=())
    _runs(study, [(RunState.failed, QUOTA, None, None)] * 3
          + [(RunState.failed, "[Errno 28] No space left on device", None, None)])
    with session() as s:
        runs = s.exec(service.select(Run).where(Run.study_id == study)).all()
    groups = view.failure_groups(runs)
    assert [(g["kind"], len(g["runs"])) for g in groups] == [("quota", 3), ("disk_full", 1)]
    assert "Retry once it has finished" in groups[0]["hint"]

    quota_ids = [r.id for r in groups[0]["runs"]]
    made = service.retry_failed(study, quota_ids)
    assert [r.name for r in made] == ["m-0-retry", "m-1-retry", "m-2-retry"]
    assert all(r.state is RunState.queued and r.config["train_args"] == {"epochs": 3} for r in made)
    with session() as s:
        runs = s.exec(service.select(Run).where(Run.study_id == study)).all()
    assert [g["kind"] for g in view.failure_groups(runs)] == ["disk_full"]  # retried ones leave the list
    with pytest.raises(ValueError, match="no failed runs"):
        service.retry_failed(study, quota_ids)


def test_retry_route(db, fake_scheduler):
    study = seed(models=())
    _runs(study, [(RunState.failed, QUOTA, None, None)])
    client = TestClient(app)
    r = client.post(f"/studies/{study}/retry", json={})
    assert r.status_code == 200 and r.json()["created"][0]["name"] == "m-0-retry"
    assert client.post(f"/studies/{study}/retry", json={}).status_code == 400


# ---- chart ---------------------------------------------------------------------------
def test_tradeoff_chart_frontier_and_skips_broken_runs():
    row = lambda i, m, g: SimpleNamespace(run_id=i, name=f"r{i}", map50_95=m, gflops=g)
    rows = [row(1, 0.80, 6.5), row(2, 0.78, 8.2), row(3, 0.85, 110), row(4, 0.81, 258), row(5, 0.0, 258)]
    chart = view.tradeoff_chart(rows)
    assert {p["run_id"] for p in chart["points"]} == {1, 2, 3, 4}  # the 0.0 run isn't plotted
    assert [p["run_id"] for p in chart["points"] if p["front"]] == [1, 3]
    assert all(chart["plot"]["t"] <= p["y"] <= chart["plot"]["b"] for p in chart["points"])
    assert view.tradeoff_chart(rows[:1]) is None


# ---- samples ---------------------------------------------------------------------------
def test_dataset_sample_reads_yolo_labels(db, tmp_path):
    from PIL import Image

    from automl.web import samples

    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    Image.new("RGB", (200, 100), "white").save(root / "images" / "train" / "a.jpg")
    (root / "labels" / "train" / "a.txt").write_text("1 0.5 0.5 0.2 0.4\n0 0.25 0.25 0.1 0.1\n")
    (root / "data.yaml").write_text("path: .\ntrain: images/train\nnc: 2\nnames: [cat, dog]\n")
    with session() as s:
        ds = Dataset(url="https://x/d.zip", url_hash="hs", status=DatasetStatus.ready, path=str(root),
                     class_names_json=Dataset.dumps(["cat", "dog"]), n_classes=2)
        s.add(ds)
        s.commit()
        s.refresh(ds)
    sample = samples.sample(ds)
    assert sample["aspect"] == 2.0 and sample["image"] == f"/datasets/{ds.id}/sample.jpg"
    first = sample["boxes"][0]
    assert first["label"] == "dog" and first["x"] == pytest.approx(0.4) and first["h"] == pytest.approx(0.4)
    r = TestClient(app).get(f"/datasets/{ds.id}/sample.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert TestClient(app).get("/datasets/999/sample.jpg").status_code == 404


# ---- pages ------------------------------------------------------------------------------
def test_pages_use_the_new_layout(db, fake_scheduler):
    study = seed(models=())
    _runs(study, [(RunState.succeeded, None, 0.80, 6.5), (RunState.succeeded, None, 0.85, 110),
                  (RunState.failed, QUOTA, None, None), (RunState.running, None, None, None)])
    client = TestClient(app)
    page = client.get(f"/studies/{study}/view").text
    assert page.index("Results") < page.index("In progress") < page.index("Didn't finish") < page.index("Add experiments")
    assert "The GPU quota was full at submission" in page and "Retry this run" in page
    assert 'role="tab"' in page and "Cancel all runs" in page
    assert "<svg" in page and "mAP50-95 against GFLOPs" in page
    home = client.get("/").text
    assert "Training" in home and "Best mAP50-95" in home
    mon = client.get("/monitoring").text
    assert "Training now" in mon and "Failures in the last 7 days" in mon
    assert "Datasets" in client.get("/datasets/view").text


# ---- report and new study -------------------------------------------------------------
def test_report_groups_repeated_findings(db):
    from automl.analysis import report

    study = seed(models=())
    _runs(study, [(RunState.failed, QUOTA, None, None)] * 3 + [(RunState.failed, "[Errno 28] No space left", None, None)])
    rep = report.build(study)
    titles = [f.title for f in rep.of("caution") if "failed" in f.title]
    assert titles == ["3 runs failed", "m-3 failed"]
    quota = next(f for f in rep.of("caution") if f.title == "3 runs failed")
    assert "GPU quota was full" in quota.detail and "m-0, m-1, m-2" in quota.detail
    assert "exceeded quota" not in quota.detail  # the raw Kubernetes text stays on the run page


def test_report_page_renders_chart_and_plain_words(db, fake_scheduler):
    study = seed(models=())
    _runs(study, [(RunState.succeeded, None, 0.80, 6.5), (RunState.succeeded, None, 0.85, 110)])
    page = TestClient(app).get(f"/studies/{study}/report/view").text
    assert "mAP50-95 against GFLOPs" in page and "Learning curve" in page
    assert "None of it is written by the assistant" in page
    assert view.curve_word("overfitting") == ("Got worse later", "bad")


def test_new_study_can_reuse_a_dataset_from_its_picture(db, fake_scheduler):
    seed(models=())
    with session() as s:
        ds = s.exec(service.select(Dataset)).first()
    client = TestClient(app)
    page = client.get("/studies/new").text
    assert 'name="dataset_id" value=""' in page and f'name="dataset_id" value="{ds.id}"' in page
    r = client.post("/ui/studies", data={"name": "reuse", "dataset_id": str(ds.id), "dataset_url": ""},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].endswith("/view")
