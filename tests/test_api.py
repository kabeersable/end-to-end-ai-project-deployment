import json
from pathlib import Path

from fastapi.testclient import TestClient

from api import app
from engine import InferenceEngine


def _make_client(tmp_path: Path, max_body_bytes: int = 65536) -> TestClient:
    weights_file = tmp_path / "model.json"
    weights_data = {
        "model_type": "standard_scaler_logistic_regression",
        "features": ["tenure_months", "monthly_charges_usd"],
        "scaler_mean": [60.0, 250.0],
        "scaler_scale": [35.0, 140.0],
        "coef": [-0.8, 1.4],
        "intercept": -0.2,
        "threshold": 0.5,
    }
    weights_file.write_text(json.dumps(weights_data), encoding="utf-8")

    cfg_file = tmp_path / "config.json"
    cfg_data = {
        "model_name": "retention-classifier",
        "model_version": "1.0.0",
        "artifact_path": str(weights_file),
        "features": ["tenure_months", "monthly_charges_usd"],
        "bounds": {
            "tenure_months": {"min": 0.0, "max": 120.0},
            "monthly_charges_usd": {"min": 0.0, "max": 500.0},
        },
        "max_batch_size": 100,
        "max_body_bytes": max_body_bytes,
    }
    cfg_file.write_text(json.dumps(cfg_data), encoding="utf-8")

    eng = InferenceEngine(config_path=cfg_file)
    eng.load()
    app.state.engine = eng
    return TestClient(app)


def test_health_and_ready(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["ready"] is True
    assert h.json()["model_version"] == "1.0.0"

    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


def test_predict_success(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.post(
        "/predict",
        json={"records": [{"tenure_months": 12, "monthly_charges_usd": 120.5}]},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_version"] == "1.0.0"
    assert len(body["predictions"]) == 1


def test_predict_missing_key(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.post("/predict", json={"records": [{"tenure_months": 12}]})
    assert res.status_code == 422


def test_predict_extra_key(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.post(
        "/predict",
        json={
            "records": [
                {
                    "tenure_months": 12,
                    "monthly_charges_usd": 75.0,
                    "unexpected": 1,
                }
            ]
        },
    )
    assert res.status_code == 422


def test_predict_string_rejected(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.post(
        "/predict",
        json={"records": [{"tenure_months": "12", "monthly_charges_usd": 75.0}]},
    )
    assert res.status_code == 422


def test_predict_nan_and_inf_rejected(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    for token in ["NaN", "inf", "-inf"]:
        payload = (
            '{"records": [{"tenure_months": 12, "monthly_charges_usd": '
            + token
            + "}]} "
        )
        res = client.post(
            "/predict",
            content=payload,
            headers={"Content-Type": "application/json"},
        )
        assert res.status_code in (400, 422)


def test_predict_boundaries(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ok = client.post(
        "/predict",
        json={
            "records": [
                {"tenure_months": 0, "monthly_charges_usd": 0.0},
                {"tenure_months": 120, "monthly_charges_usd": 500.0},
            ]
        },
    )
    assert ok.status_code == 200

    bad = client.post(
        "/predict",
        json={"records": [{"tenure_months": 121, "monthly_charges_usd": 500.0}]},
    )
    assert bad.status_code == 422


def test_predict_oversized_payload(tmp_path: Path) -> None:
    client = _make_client(tmp_path, max_body_bytes=128)
    raw = json.dumps(
        {"records": [{"tenure_months": 10, "monthly_charges_usd": 50.0}] * 10}
    )
    res = client.post(
        "/predict",
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 413
