import json

from starlette.requests import Request

from automl.api.app import training_models, ui_add_experiments


def test_form_download_failure_returns_inline_error(monkeypatch):
    def fail(*args):
        raise ValueError("Checkpoint download unavailable")

    monkeypatch.setattr("automl.api.app.service.add_experiments", fail)
    request = Request({"type": "http", "headers": [(b"accept", b"application/json")]})
    response = ui_add_experiments(
        request=request, study_id=1, models="yolov10s.pt", epochs=50,
        imgsz=640, pretrained="on", batch="", optimizer="", lr0="",
        patience="", seed="", mosaic="", mixup="", cos_lr="",
    )
    assert response.status_code == 400
    assert json.loads(response.body) == {"detail": "Checkpoint download unavailable"}
    assert "location" not in response.headers


def test_catalog_offers_correct_yolo_v10_name():
    models = training_models()["engines"][0]["models"]
    assert "yolov10s.pt" in models
    assert "yolo10s.pt" not in models
