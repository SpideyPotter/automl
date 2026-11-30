"""Goal to study: dataset search, the Parquet converter, and the plan flow."""
# ruff: noqa: F811 -- imported pytest fixture

import io
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from automl.agents import experiments
from automl.agents import goal as goal_agent
from automl.analysis import assistant
from automl.api import service
from automl.api.app import app
from automl.core.db import Dataset, DatasetStatus, GoalStatus, StudyGoal, session
from automl.datasets import search
from automl.datasets.adapters import prepare
from tests.test_scheduler import db, seed  # noqa: F401

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
Image = pytest.importorskip("PIL.Image")


# ---- the Parquet converter ------------------------------------------------------
def _jpeg(w=64, h=48):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 80, 40)).save(buf, "JPEG")
    return buf.getvalue()


def _write_parquet(root, boxes_by_split, names, with_size=True):
    features = {"objects": {"feature": {"category": {"_type": "ClassLabel", "names": names}}}}
    meta = {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    (root / "data").mkdir(parents=True)
    for split, images in boxes_by_split.items():
        rows = {"image": [], "objects": [], "width": [], "height": []}
        for boxes in images:
            rows["image"].append({"bytes": _jpeg(), "path": None})
            rows["objects"].append({"bbox": [b[1:] for b in boxes], "category": [b[0] for b in boxes]})
            rows["width"].append(64)
            rows["height"].append(48)
        if not with_size:
            del rows["width"], rows["height"]
        table = pa.table(rows).replace_schema_metadata(meta)
        pq.write_table(table, root / "data" / f"{split}-00000-of-00001.parquet")


def _labels(result, split="train"):
    return min((result.root / "labels" / split).glob("*.txt")).read_text().split()


def test_parquet_xywh_converts_to_yolo(tmp_path):
    root = tmp_path / "hf"
    _write_parquet(root, {"train": [[(1, 8.0, 4.0, 16.0, 12.0)]] * 3,
                          "validation": [[(0, 0.0, 0.0, 32.0, 24.0)]]}, ["cat", "dog"])
    result = prepare(root)
    assert result.class_names == ["cat", "dog"]
    assert result.stats["adapter"]["source_format"] == "hf-parquet"
    assert set(result.stats["splits"]) >= {"train", "val"}
    cid, cx, _cy, w, _h = _labels(result)
    assert cid == "1" and float(cx) == pytest.approx(16 / 64) and float(w) == pytest.approx(0.25)


def test_parquet_xyxy_is_recognised(tmp_path):
    root = tmp_path / "hf"
    # As xywh these run off the image (40 + 40 > 64); as xyxy they fit.
    _write_parquet(root, {"train": [[(0, 40.0, 30.0, 60.0, 46.0)]] * 4,
                          "validation": [[(0, 40.0, 30.0, 60.0, 46.0)]]}, ["pothole"], with_size=False)
    result = prepare(root)
    _, cx, _, w, _ = _labels(result)
    assert float(w) == pytest.approx(20 / 64) and float(cx) == pytest.approx(50 / 64)


def test_parquet_needs_split_names(tmp_path):
    root = tmp_path / "hf"
    _write_parquet(root, {"train": [[(0, 1.0, 1.0, 5.0, 5.0)]]}, ["a"])
    (root / "data" / "train-00000-of-00001.parquet").rename(root / "data" / "part0.parquet")
    with pytest.raises(ValueError, match="train/validation/test"):
        prepare(root)


# ---- search ---------------------------------------------------------------------
def test_fallback_plan_keeps_the_objects():
    queries, classes = search.fallback_plan("Detect potholes on roads from a dashcam")
    assert queries[0] == "pothole road" and "pothole" in classes
    with pytest.raises(search.SearchError):
        search.fallback_plan("the and of")


def _transport(hf_list, rf_results, hf_detail):
    def handler(request: httpx.Request):
        if request.url.host == "huggingface.co" and request.url.path == "/api/datasets":
            return httpx.Response(200, json=hf_list)
        if request.url.host == "huggingface.co":
            repo = request.url.path.removeprefix("/api/datasets/")
            return httpx.Response(200, json=hf_detail.get(repo, {"siblings": []}))
        if request.url.host == "api.roboflow.com":
            assert request.url.params["api_key"] == "rf-key"
            return httpx.Response(200, json={"results": rf_results})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


HF_LIST = [
    {"id": "a/potholes", "downloads": 500, "tags": ["license:cc-by-4.0", "size_categories:1K<n<10K"],
     "cardData": {"dataset_info": {"features": [{"name": "objects", "sequence": [
         {"name": "category", "dtype": {"class_label": {"names": {"0": "pothole"}}}}]}]}}},
    {"id": "b/scripted-potholes", "downloads": 9000, "tags": [], "cardData": {}},
    {"id": "c/gated-potholes", "gated": "auto", "tags": [], "cardData": {}},
]
HF_DETAIL = {
    "a/potholes": {"siblings": [{"rfilename": "data/train-0.parquet"}]},
    "b/scripted-potholes": {"siblings": [{"rfilename": "potholes.py"}]},
    "c/gated-potholes": {"gated": "auto", "siblings": []},
}
RF = [
    {"name": "Potholes", "url": "https://universe.roboflow.com/ws/potholes-x1", "type": "object-detection",
     "classes": ["pothole"], "classCount": 1, "images": 4000, "license": "CC BY 4.0", "latestVersion": 7},
    {"name": "Seg", "url": "https://universe.roboflow.com/ws/seg", "type": "instance-segmentation",
     "classes": ["pothole"], "latestVersion": 1},
    {"name": "No export", "url": "https://universe.roboflow.com/ws/none", "type": "object-detection",
     "classes": ["pothole"], "latestVersion": None},
]


@pytest.fixture
def no_llm(monkeypatch):
    monkeypatch.setattr(assistant, "available", lambda: (False, "no key"))


def test_search_without_llm_ranks_by_score(db, monkeypatch, no_llm):
    monkeypatch.setenv("AUTOML_ROBOFLOW_API_KEY", "rf-key")
    from automl.core import config
    config.get_settings.cache_clear()
    client = httpx.Client(transport=_transport(HF_LIST, RF, HF_DETAIL))
    result = search.search(search.SearchRequest(goal="find potholes"), client=client)
    assert result.ranked_by == "heuristic" and result.queries == ["pothole"]
    by_id = {c.id: c for c in result.candidates}
    rf = by_id["rf:ws/potholes-x1"]
    assert rf.url == "https://universe.roboflow.com/ws/potholes-x1/dataset/7"
    assert "rf:ws/seg" not in by_id and "rf:ws/none" not in by_id
    assert by_id["hf:a/potholes"].format == "parquet" and by_id["hf:a/potholes"].supported
    assert not by_id["hf:b/scripted-potholes"].supported
    assert not by_id["hf:c/gated-potholes"].supported
    # Readable datasets with the wanted class come before unreadable ones.
    order = [c.id for c in result.candidates]
    assert order.index("hf:a/potholes") < order.index("hf:b/scripted-potholes")


def test_roboflow_is_skipped_without_a_key(db, monkeypatch, no_llm):
    monkeypatch.delenv("AUTOML_ROBOFLOW_API_KEY", raising=False)
    from automl.core import config
    config.get_settings.cache_clear()
    monkeypatch.setattr(config.get_settings(), "roboflow_api_key", None)
    client = httpx.Client(transport=_transport(HF_LIST, RF, HF_DETAIL))
    result = search.search(search.SearchRequest(goal="potholes"), client=client)
    assert all(c.source == "huggingface" for c in result.candidates)
    assert any("AUTOML_ROBOFLOW_API_KEY" in n for n in result.notes)


def _llm(monkeypatch, *replies):
    import sys
    seen, answers = [], iter(replies)

    def complete(_litellm, _model, messages, _key, **kwargs):
        seen.append(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(answers)))])

    monkeypatch.setattr(assistant, "available", lambda: (True, "ready"))
    monkeypatch.setattr(assistant, "_complete", complete)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace())
    return seen


def test_llm_picks_are_checked_against_the_candidates(monkeypatch):
    seen = _llm(monkeypatch, json.dumps({"picks": [
        {"id": "hf:invented/one", "why": "not a candidate"},
        {"id": "hf:a/potholes", "why": "pothole class"},
        {"id": "hf:a/potholes", "why": "repeat"},
    ]}))
    cands = [search.Candidate(source="huggingface", id="hf:a/potholes", title="a/potholes",
                              url="u", page_url="u")]
    picked = search.llm_rank("potholes", cands)
    assert [c.id for c in picked] == ["hf:a/potholes"] and picked[0].why == "pothole class"
    assert "untrusted" in seen[0][0]["content"]


def test_a_goal_that_is_not_detection_is_refused(monkeypatch):
    _llm(monkeypatch, json.dumps({"detection_goal": False, "queries": [], "classes": []}))
    with pytest.raises(search.SearchError, match="object detection"):
        search.plan_queries("write me a poem")


def test_search_route_maps_errors(db, monkeypatch):
    def boom(_req):
        raise search.SearchError("describe the objects")
    monkeypatch.setattr(search, "search", boom)
    client = TestClient(app)
    r = client.post("/datasets/search", json={"goal": "hello there"})
    assert r.status_code == 400 and r.json()["detail"] == "describe the objects"
    assert client.post("/datasets/search", json={"goal": "x"}).status_code == 422


# ---- goal to study --------------------------------------------------------------
@pytest.fixture
def quiet(monkeypatch):
    """No background fetch or planning threads: tests drive _plan themselves."""
    def register(url, source="auto"):
        with session() as s:
            ds = Dataset(url=url, url_hash=url[-12:], status=DatasetStatus.fetching)
            s.add(ds)
            s.commit()
            s.refresh(ds)
            return ds
    monkeypatch.setattr(service, "register_dataset", register)
    monkeypatch.setattr(goal_agent, "start", lambda study_id: None)
    monkeypatch.setattr(goal_agent, "POLL_SECONDS", 0.01)


PLAN = experiments.ExperimentPlan(summary="two small models", models=[])


def _set_dataset(study_id, status, error=None):
    from automl.core.db import Study
    with session() as s:
        ds = s.get(Dataset, s.get(Study, study_id).dataset_id)
        ds.status, ds.error = status, error
        s.add(ds)
        s.commit()


def test_from_goal_creates_a_study_and_waits_for_review(db, quiet, monkeypatch):
    from automl.core.schemas import ModelConfig
    plan = experiments.ExperimentPlan(summary="yolo11n for 20 epochs",
                                      models=[ModelConfig(model="yolo11n.pt", epochs=20)])
    monkeypatch.setattr(experiments, "prepare", lambda ds, g: plan)
    queued = []
    monkeypatch.setattr(service, "add_experiments",
                        lambda sid, models: queued.append(models) or [SimpleNamespace(id=1, name="r", model="m")])
    client = TestClient(app)
    r = client.post("/studies/from-goal", json={
        "goal": "count potholes", "candidate": {"url": "https://universe.roboflow.com/ws/p/dataset/7",
                                                 "title": "Pothole Dataset v2"}})
    assert r.status_code == 201, r.text
    study_id = r.json()["id"]
    assert r.json()["name"] == "pothole-dataset-v2"
    assert r.json()["goal"]["status"] == "waiting_for_dataset"
    assert client.post(f"/studies/{study_id}/goal/queue").status_code == 409

    _set_dataset(study_id, DatasetStatus.ready)
    goal_agent._plan(study_id)
    body = client.get(f"/studies/{study_id}/goal").json()
    assert body["status"] == "ready" and body["plan"]["summary"] == "yolo11n for 20 epochs"
    assert queued == []  # nothing queued until a person says so

    assert client.post(f"/studies/{study_id}/goal/queue").status_code == 200
    assert len(queued) == 1 and queued[0][0].model == "yolo11n.pt"
    assert client.post(f"/studies/{study_id}/goal/queue").status_code == 409


def test_auto_queue_and_failed_dataset(db, quiet, monkeypatch):
    from automl.core.schemas import ModelConfig
    monkeypatch.setattr(experiments, "prepare", lambda ds, g: experiments.ExperimentPlan(
        summary="s", models=[ModelConfig(model="yolo11n.pt")]))
    queued = []
    monkeypatch.setattr(service, "add_experiments", lambda sid, models: queued.append(sid) or [])
    auto = goal_agent.create(goal_agent.GoalStudyCreate(
        goal="drones", auto_queue=True, candidate={"url": "https://x.example/a.zip"}))
    _set_dataset(auto.id, DatasetStatus.ready)
    goal_agent._plan(auto.id)
    assert queued == [auto.id] and goal_agent.get(auto.id).status is GoalStatus.queued

    bad = goal_agent.create(goal_agent.GoalStudyCreate(
        goal="drones", candidate={"url": "https://x.example/b.zip"}))
    _set_dataset(bad.id, DatasetStatus.failed, "no data.yaml")
    goal_agent._plan(bad.id)
    row = goal_agent.get(bad.id)
    assert row.status is GoalStatus.failed and "no data.yaml" in row.error


def test_planner_outage_can_be_retried(db, quiet, monkeypatch):
    def down(ds, g):
        raise assistant.AssistantUnavailable("rate limited")
    monkeypatch.setattr(experiments, "prepare", down)
    study = goal_agent.create(goal_agent.GoalStudyCreate(
        goal="drones", candidate={"url": "https://x.example/c.zip"}))
    _set_dataset(study.id, DatasetStatus.ready)
    goal_agent._plan(study.id)
    assert goal_agent.get(study.id).status is GoalStatus.failed
    client = TestClient(app)
    r = client.post(f"/studies/{study.id}/goal/plan")
    assert r.status_code == 202 and r.json()["status"] == "waiting_for_dataset"
    assert client.post(f"/studies/{study.id}/goal/plan").status_code == 409


def test_candidate_url_must_be_http(db, quiet):
    client = TestClient(app)
    r = client.post("/studies/from-goal", json={"goal": "cars", "candidate": {"url": "file:///etc/passwd"}})
    assert r.status_code == 422
    study = seed(models=())
    assert client.get(f"/studies/{study}/goal").status_code == 404
    with session() as s:
        assert s.get(StudyGoal, study) is None


@pytest.fixture
def fake_scheduler(monkeypatch):
    monkeypatch.setattr("automl.api.app.scheduler", SimpleNamespace(
        last_capacity=None, last_error=None, backend=SimpleNamespace(name="local"),
        profile=SimpleNamespace(concurrency=1), queue_positions=dict))


def test_study_page_shows_the_goal_and_plan(db, quiet, fake_scheduler, monkeypatch):
    from automl.core.schemas import ModelConfig
    monkeypatch.setattr(experiments, "prepare", lambda ds, g: experiments.ExperimentPlan(
        summary="Try yolo11n first.", models=[ModelConfig(model="yolo11n.pt", epochs=30)]))
    study = goal_agent.create(goal_agent.GoalStudyCreate(
        goal="spot drones in the sky", candidate={"url": "https://x.example/d.zip", "title": "Drones"}))
    client = TestClient(app)
    waiting = client.get(f"/studies/{study.id}/view").text
    assert "spot drones in the sky" in waiting and 'hx-trigger="every 4s"' in waiting
    _set_dataset(study.id, DatasetStatus.ready)
    goal_agent._plan(study.id)
    page = client.get(f"/studies/{study.id}/view").text
    assert "Try yolo11n first." in page and "Queue these experiments" in page
    assert client.get(f"/studies/{study.id}").json()["goal"]["status"] == "ready"


def test_agent_page_shows_image_cards(db, monkeypatch, fake_scheduler):
    rf_preview = search.Preview(image="https://source.roboflow.com/a/thumb.jpg",
                                overlay="https://source.roboflow.com/a/annotation-pothole.png")
    hf_preview = search.Preview(image="https://datasets-server.huggingface.co/assets/x/0.jpg", aspect=1.5,
                                boxes=[search.Box(x=0.1, y=0.2, w=0.3, h=0.4, cls=7, label="car <i>")])
    cand = search.Candidate(source="roboflow", id="rf:ws/p", title="Potholes <b>", url="https://u/dataset/2",
                            page_url="https://u", classes=["pothole"], images=900, license="CC BY 4.0",
                            format="yolo", why="pothole only", preview=rf_preview)
    hf = cand.model_copy(update={"id": "hf:a/b", "source": "huggingface", "title": "a/b", "preview": hf_preview})
    blocked = cand.model_copy(update={"id": "hf:x/y", "supported": False, "format": "gated", "preview": None})
    monkeypatch.setattr(search, "search", lambda req: search.SearchResult(
        goal=req.goal, queries=["pothole"], wanted_classes=["pothole"], ranked_by="llm",
        candidates=[cand, hf, blocked], searched=12))
    client = TestClient(app)
    empty = client.get("/agent")
    assert empty.status_code == 200 and "Find a dataset for" in empty.text and "Try" in empty.text
    page = client.get("/agent", params={"goal": "potholes"}).text
    assert "Potholes &lt;b&gt;" in page and "car &lt;i&gt;" in page  # third-party text is escaped
    assert page.count("Use this dataset") == 2  # not for the unreadable one
    assert 'src="https://source.roboflow.com/a/annotation-pothole.png"' in page
    assert '<rect class="k2" x="0.1" y="0.2" width="0.3" height="0.4"/>' in page  # cls 7 -> colour 2
    assert "Found 12 datasets" in page and "No sample image" in page
    assert 'name="url" value="https://u/dataset/2"' in page
    old = client.get("/find", params={"goal": "potholes"}, follow_redirects=False)
    assert old.status_code == 308 and old.headers["location"] == "/agent?goal=potholes"
    assert 'href="/agent"' in client.get("/").text


def test_preview_images_only_from_known_hosts():
    assert search._image_url("https://source.roboflow.com/x.jpg")
    assert search._image_url("http://source.roboflow.com/x.jpg") is None
    assert search._image_url("https://evil.example/x.jpg") is None
    assert search._image_url("javascript:alert(1)") is None
    assert search._rf_preview({"thumbnail": "https://evil.example/t.jpg"}) is None


def test_hf_preview_reads_boxes_from_the_viewer():
    def handler(request):
        if request.url.path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "train"}]})
        return httpx.Response(200, json={
            "features": [{"name": "objects", "type": {"category": {"_type": "ClassLabel", "names": ["cat", "dog"]}}}],
            "rows": [{"row": {"image": {"src": "https://datasets-server.huggingface.co/a.jpg",
                                         "width": 200, "height": 100},
                              "objects": {"bbox": [[20, 10, 40, 30]], "category": [1]}}}]})
    p = search.hf_preview("a/b", httpx.Client(transport=httpx.MockTransport(handler)))
    assert p.aspect == 2.0 and len(p.boxes) == 1
    b = p.boxes[0]
    assert (b.x, b.y, b.w, b.h, b.label) == (0.1, 0.1, 0.2, 0.3, "dog")


def test_recent_goals_on_the_agent_page(db, quiet, fake_scheduler):
    goal_agent.create(goal_agent.GoalStudyCreate(goal="find ripe tomatoes",
                                                 candidate={"url": "https://x.example/t.zip"}))
    page = TestClient(app).get("/agent").text
    assert "Your goals" in page and "find ripe tomatoes" in page and "Downloading the dataset" in page


def test_queueing_an_old_plan_lowers_a_batch_too_big_for_the_gpu(db, quiet, monkeypatch):
    from automl.core.schemas import ModelConfig
    # A plan saved before the planner capped batches.
    monkeypatch.setattr(experiments, "prepare", lambda ds, g: experiments.ExperimentPlan(
        summary="s", models=[ModelConfig(model="rtdetr-l.pt", batch=16)]))
    queued = []
    monkeypatch.setattr(service, "add_experiments", lambda sid, models: queued.extend(models) or [])
    study = goal_agent.create(goal_agent.GoalStudyCreate(
        goal="drones", candidate={"url": "https://x.example/d.zip"}))
    _set_dataset(study.id, DatasetStatus.ready)
    goal_agent._plan(study.id)
    goal_agent.queue(study.id)
    assert [m.batch for m in queued] == [2]
