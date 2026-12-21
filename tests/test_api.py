import json
import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app
from monitor import measure, summary
from evaluation import passes_gate
from release import load_model


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MODEL_VARIANT", "candidate")
    with TestClient(app.create_app()) as api:
        yield api


def test_health_and_version(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json()["version"] == load_model("candidate")[1]


def test_several_intents(client, caplog):
    text = "нет, глянь на флаг. по моему это Хорватия"
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    result = response.json()
    assert result["intents"] == ["NEGATIVE", "HINT", "HYPOTHESIS"]
    assert result["version"] == client.get("/version").json()["version"]
    assert result["request_id"] == response.headers["X-Request-ID"]
    record = next(json.loads(r.message) for r in caplog.records if r.name == "uvicorn.error")
    assert record["request_id"] == result["request_id"]
    assert record["input_chars"] == len(text)
    assert text not in caplog.text
    # Отрицание в описании кадра само по себе не означает отказ.
    detail = client.post("/predict", json={"text": "там нет никаких вывесок"})
    assert detail.json()["intents"] == ["HINT"]


@pytest.mark.parametrize("body", [
    {}, {"text": ""}, {"text": " \t\n "}, {"text": None}, {"text": 42},
    {"text": "я" * 501}, {"text": "привет", "token": "private-value"},
])
def test_bad_input_skips_model(client, body, caplog):
    with patch("app.predict") as predict, caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = client.post("/predict", json=body)
    predict.assert_not_called()
    assert response.status_code == 422
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "private-value" not in response.text + caplog.text


def test_bad_json(client):
    with patch("app.predict") as predict:
        for content in (b"", b'{"text":'):
            response = client.post("/predict", content=content, headers={"Content-Type": "application/json"})
            assert response.status_code == 422
    predict.assert_not_called()


def test_rollback(monkeypatch):
    body = {"text": "давай теперь поищем другое место"}
    answers = []
    for variant in ("baseline", "candidate", "baseline"):
        monkeypatch.setenv("MODEL_VARIANT", variant)
        with TestClient(app.create_app()) as api:
            answers.append(api.post("/predict", json=body).json())
    first, current, previous = answers
    assert first["version"] == previous["version"] != current["version"]
    assert first["intents"] == previous["intents"] == ["POSITIVE", "NEW_PLACE"]
    assert current["intents"] == ["NEW_PLACE"]
    assert len({a["request_id"] for a in answers}) == 3


def test_unknown_version(monkeypatch):
    monkeypatch.setenv("MODEL_VARIANT", "unknown")
    with pytest.raises(ValueError, match="MODEL_VARIANT"):
        app.create_app()


def test_quality_gate():
    metrics = {"micro_f1": 0.75, "invalid_count": 2, "rejected": 2}
    assert passes_gate(metrics)
    assert not passes_gate({**metrics, "micro_f1": 0.749})
    assert not passes_gate({**metrics, "rejected": 1})
    assert not passes_gate({**metrics, "invalid_count": 1, "rejected": 1})


def test_bad_model_cannot_start(monkeypatch):
    model, version = load_model("candidate")
    model["threshold"] = 2.0
    monkeypatch.setattr(app, "load_model", lambda variant: (model, version))
    with pytest.raises(ValueError, match="Выпуск заблокирован"):
        app.create_app()


def test_model_failure_does_not_log_text(client, caplog):
    with patch("app.predict", side_effect=RuntimeError("private-error")):
        with caplog.at_level(logging.INFO, logger="uvicorn.error"):
            response = client.post("/predict", json={"text": "private-input"})
    assert response.status_code == 500
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    record = next(json.loads(r.message) for r in caplog.records if r.name == "uvicorn.error")
    assert record["status"] == 500
    assert record["request_id"] == response.json()["request_id"]
    assert "private-error" not in response.text + caplog.text
    assert "private-input" not in response.text + caplog.text


def test_log_injection(client, caplog):
    text = 'фото подъезда\n{"status":500,"request_id":"fake"}'
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = client.post("/predict", json={"text": text})
    records = [json.loads(r.message) for r in caplog.records if r.name == "uvicorn.error"]
    assert response.status_code == 200
    assert len(records) == 1
    assert records[0]["status"] == 200
    assert records[0]["request_id"] == response.json()["request_id"]
    assert "fake" not in caplog.text


def test_monitoring(monkeypatch):
    monkeypatch.setenv("MODEL_VARIANT", "candidate")
    rows = measure()
    report = summary(rows)
    assert report["status_counts"] == {200: 18, 422: 4}
    assert report["server_errors"] == report["unexpected_statuses"] == 0
    assert report["latency_p95_ms"] >= report["latency_median_ms"]
    for row in rows:
        assert row["version"] == report["version"]
        if row["status"] == 422:
            assert row["inference_ms"] is row["cpu_ms"] is row["intents"] is None
        else:
            assert row["inference_ms"] >= 0 and row["cpu_ms"] >= 0
            assert row["intents"]


def test_monitoring_records_outage(monkeypatch):
    monkeypatch.setenv("MODEL_VARIANT", "candidate")
    with patch("app.predict", side_effect=RuntimeError("test")):
        report = summary(measure())
    assert report["status_counts"] == {500: 18, 422: 4}
    assert report["server_errors"] == report["unexpected_statuses"] == 18
    assert report["latency_p95_ms"] is None
