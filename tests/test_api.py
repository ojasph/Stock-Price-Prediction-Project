"""
tests/test_api.py
-----------------
Unit tests for the FastAPI prediction service.
Uses FastAPI TestClient (no real Docker / MLflow needed).
The model is injected directly into app.state so tests are fast and isolated.

Run with:
    pytest tests/test_api.py -v
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.api.main import create_app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "log_return", "pct_return",
    "sma_5", "close_to_sma_5", "sma_20", "close_to_sma_20",
    "rsi", "macd_line", "macd_signal", "macd_hist",
    "bb_upper", "bb_mid", "bb_lower", "bb_width",
    "atr", "volatility",
    "volume_sma_5", "volume_ratio",
    "log_return_lag1", "log_return_lag2", "log_return_lag3", "log_return_lag5",
]


@pytest.fixture
def dummy_model():
    """A tiny, pre-fitted RandomForest that matches the API's feature space."""
    np.random.seed(0)
    n = 200
    X = np.random.randn(n, len(FEATURE_NAMES))
    y = np.random.randint(0, 2, n)
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    model.fit(X, y)
    return model


@pytest.fixture
def client(dummy_model, tmp_path):
    """
    TestClient with a pre-loaded model injected into app.state.
    Skips the MLflow startup entirely — no network or mlruns dir needed.
    """
    app = create_app()
    app.state._testing      = True   # bypass MLflow lifespan
    app.state.model         = dummy_model
    app.state.model_uri     = "test://dummy"
    app.state.model_version = "test-v1"

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


@pytest.fixture
def sample_payload():
    """A valid PredictRequest payload with realistic feature values."""
    return {
        "log_return":       0.0123,
        "pct_return":       0.0124,
        "sma_5":            182.5,
        "close_to_sma_5":   0.005,
        "sma_20":           180.0,
        "close_to_sma_20":  0.014,
        "rsi":              58.3,
        "macd_line":        1.2,
        "macd_signal":      0.9,
        "macd_hist":        0.3,
        "bb_upper":         190.0,
        "bb_mid":           180.0,
        "bb_lower":         170.0,
        "bb_width":         0.111,
        "atr":              3.4,
        "volatility":       0.21,
        "volume_sma_5":     55_000_000.0,
        "volume_ratio":     1.1,
        "log_return_lag1":  0.008,
        "log_return_lag2": -0.003,
        "log_return_lag3":  0.011,
        "log_return_lag5":  0.005,
    }


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_status_is_ok(self, client):
        resp = client.get("/health")
        assert resp.json()["status"] == "ok"

    def test_version_present(self, client):
        resp = client.get("/health")
        assert "version" in resp.json()


# ---------------------------------------------------------------------------
# GET /ready
# ---------------------------------------------------------------------------

class TestReady:
    def test_ready_when_model_loaded(self, client):
        resp = client.get("/ready")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ready"
        assert resp.json()["model_loaded"] is True

    def test_not_ready_when_no_model(self, tmp_path):
        """503 is returned when model is absent from app.state."""
        app = create_app()
        app.state._testing = True   # bypass MLflow lifespan
        app.state.model    = None   # simulate startup failure
        with TestClient(app, raise_server_exceptions=False) as c:
            resp = c.get("/ready")
        assert resp.status_code == 503

    def test_model_uri_in_response(self, client):
        resp = client.get("/ready")
        assert resp.json()["model_uri"] == "test://dummy"


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------

class TestPredict:
    def test_returns_200(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        assert resp.status_code == 200

    def test_prediction_is_binary(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        assert resp.json()["prediction"] in [0, 1]

    def test_label_matches_prediction(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        body = resp.json()
        if body["prediction"] == 1:
            assert body["label"] == "UP"
        else:
            assert body["label"] == "DOWN"

    def test_probabilities_sum_to_one(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        body = resp.json()
        total = body["probability_up"] + body["probability_down"]
        assert abs(total - 1.0) < 1e-6

    def test_probabilities_in_range(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        body = resp.json()
        assert 0.0 <= body["probability_up"]   <= 1.0
        assert 0.0 <= body["probability_down"] <= 1.0

    def test_model_version_returned(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        assert resp.json()["model_version"] == "test-v1"

    def test_predicted_at_present(self, client, sample_payload):
        resp = client.post("/predict", json=sample_payload)
        assert "predicted_at" in resp.json()

    def test_missing_feature_returns_422(self, client, sample_payload):
        """Request missing a required feature should fail validation."""
        payload = {k: v for k, v in sample_payload.items() if k != "rsi"}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_rsi_out_of_range_returns_422(self, client, sample_payload):
        """RSI must be in [0, 100] — Pydantic enforces this."""
        payload = {**sample_payload, "rsi": 150.0}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_no_model_returns_503(self, sample_payload, tmp_path):
        """503 when model is not available."""
        app = create_app()
        app.state._testing = True   # bypass MLflow lifespan
        app.state.model    = None
        with TestClient(app, raise_server_exceptions=False) as c:
            resp = c.post("/predict", json=sample_payload)
        assert resp.status_code == 503

    def test_multiple_requests_consistent(self, client, sample_payload):
        """Same payload should produce the same deterministic result."""
        r1 = client.post("/predict", json=sample_payload).json()
        r2 = client.post("/predict", json=sample_payload).json()
        assert r1["prediction"]     == r2["prediction"]
        assert r1["probability_up"] == r2["probability_up"]


# ---------------------------------------------------------------------------
# Prediction logging
# ---------------------------------------------------------------------------

class TestPredictionLogging:
    def test_log_file_created_after_predict(self, client, sample_payload, tmp_path, monkeypatch):
        """Each POST /predict should append a record to the JSONL log."""
        import json
        from pathlib import Path
        from src.api import utils as api_utils

        log_path = tmp_path / "prediction_log.jsonl"
        monkeypatch.setattr(api_utils, "_PREDICTION_LOG", log_path)

        # Re-wire the logger used in routes
        from src.api import routes
        routes._prediction_logger = api_utils.PredictionLogger(log_path)

        client.post("/predict", json=sample_payload)

        assert log_path.exists()
        records = log_path.read_text().strip().split("\n")
        assert len(records) == 1
        record = json.loads(records[0])
        assert "prediction"  in record
        assert "features"    in record
        assert "timestamp"   in record
