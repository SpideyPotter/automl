# ruff: noqa: F811
from types import SimpleNamespace

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from automl.api.app import app
from automl.backends.base import Capacity
from automl.core.db import Run, RunState, session
from tests.test_scheduler import db, seed  # noqa: F401


def scrape():
    # Skip lifespan: monitoring tests must never start a trainer.
    response = TestClient(app).get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for family in text_string_to_metric_families(response.text)
        for s in family.samples
    }


def test_scrape_tracks_database_changes(db, monkeypatch):
    monkeypatch.setattr("automl.api.app.scheduler", None)
    seed()
    first = scrape()
    assert first["automl_runs", (("state", "queued"),)] == 1
    assert first["automl_runs", (("state", "failed"),)] == 0
    assert first["automl_capacity_known", ()] == 0
    assert ("automl_slots_free", ()) not in first
    with session() as s:
        run = s.get(Run, 1)
        run.state = RunState.failed
        s.add(run)
        s.commit()
    second = scrape()
    assert second["automl_runs", (("state", "queued"),)] == 0
    assert second["automl_runs", (("state", "failed"),)] == 1


def test_scheduler_capacity_and_error(db, monkeypatch):
    scheduler = SimpleNamespace(last_error="private error", last_capacity=Capacity(1, 2))
    monkeypatch.setattr("automl.api.app.scheduler", scheduler)
    metrics = scrape()
    assert metrics["automl_scheduler_error", ()] == 1
    assert metrics["automl_slots_free", ()] == 1
    assert metrics["automl_slots_total", ()] == 2
    scheduler.last_error = None
    assert scrape()["automl_scheduler_error", ()] == 0
