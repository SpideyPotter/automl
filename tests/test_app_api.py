"""JSON fields the Android app reads to match the web pages."""
# ruff: noqa: F811 -- imported pytest fixture

from fastapi.testclient import TestClient

from automl.api import service
from automl.api.app import app
from automl.core.db import Dataset, DatasetStatus, GoalStatus, RunState, StudyGoal, session
from tests.test_scheduler import db, seed  # noqa: F401
from tests.test_ui_pages import QUOTA, _runs, fake_scheduler  # noqa: F401


def test_study_json_has_phase_failure_groups_and_retries(db, fake_scheduler):
    study = seed(models=())
    _runs(study, [(RunState.failed, QUOTA, None, None)] * 2 + [(RunState.succeeded, None, 0.8, 6.5)])
    client = TestClient(app)
    body = client.get(f"/studies/{study}").json()
    assert body["phase"] == {"text": "Finished", "tone": "ok"}
    failed = [r for r in body["runs"] if r["state"] == "failed"]
    assert failed[0]["diagnosis"]["kind"] == "quota" and failed[0]["retried_as"] is None
    assert failed[0]["state_text"] == "Failed" and failed[0]["epochs"] == 3
    [group] = body["failure_groups"]
    assert group["kind"] == "quota" and group["run_ids"] == [r["id"] for r in failed] and group["retryable"]

    service.retry_failed(study, [failed[0]["id"]])
    body = client.get(f"/studies/{study}").json()
    first = next(r for r in body["runs"] if r["id"] == failed[0]["id"])
    assert first["retried_as"] is not None
    assert body["failure_groups"][0]["run_ids"] == [failed[1]["id"]]  # the retried one left the group
    assert body["phase"]["text"] == "Waiting for the GPU"

    [row] = [s for s in client.get("/studies").json() if s["id"] == study]
    assert row["phase"]["text"] == "Waiting for the GPU" and row["best_map50_95"] == 0.8
    assert row["runs"] == 4 and row["from_goal"] is False and "dataset_name" in row


def test_dataset_json_has_name_and_problem(db):
    with session() as s:
        ds = Dataset(url="https://universe.roboflow.com/w/drone-ovp18/dataset/5", url_hash="h1",
                     status=DatasetStatus.failed, error="RoboflowError: Version number 9 is not found")
        s.add(ds)
        s.commit()
        s.refresh(ds)
    body = TestClient(app).get(f"/datasets/{ds.id}").json()
    assert body["name"] == "drone-ovp18 v5" and body["status_text"] == "Needs attention"
    assert body["problem"]["message"] == "Roboflow has no such version of this dataset"
    assert body["sample"] is None
    listed = next(d for d in TestClient(app).get("/datasets").json() if d["id"] == ds.id)
    assert listed["name"] == "drone-ovp18 v5"


def test_goals_list_newest_first(db, fake_scheduler):
    a, b = seed(models=()), seed(models=())
    with session() as s:
        s.add(StudyGoal(study_id=a, goal="find drones", status=GoalStatus.ready))
        s.add(StudyGoal(study_id=b, goal="count helmets", status=GoalStatus.planning))
        s.commit()
    goals = TestClient(app).get("/goals").json()
    assert [g["goal"] for g in goals] == ["count helmets", "find drones"]
    assert goals[0]["status_text"] == "Drafting experiments" and goals[1]["status_text"] == "Plan ready to review"
    assert goals[0]["study_id"] == b and goals[0]["study_name"]
    assert len(TestClient(app).get("/goals?limit=1").json()) == 1


def test_sample_image_is_made_on_first_request(db, tmp_path):
    from PIL import Image

    from automl.web import samples

    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    Image.new("RGB", (64, 64), "white").save(root / "images" / "train" / "a.jpg")
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n")
    with session() as s:
        ds = Dataset(url="https://x/fresh.zip", url_hash="fresh", status=DatasetStatus.ready, path=str(root),
                     class_names_json=Dataset.dumps(["cat"]), n_classes=1)
        s.add(ds)
        s.commit()
        s.refresh(ds)
    thumb = samples._thumb_path(ds.id)
    thumb.unlink(missing_ok=True)
    samples._sample.cache_clear()
    r = TestClient(app).get(f"/datasets/{ds.id}/sample.jpg")  # no page has shown it yet
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    sample = TestClient(app).get(f"/datasets/{ds.id}").json()["sample"]
    assert sample["image"].endswith("/sample.jpg") and len(sample["boxes"]) == 2
