"""
tests/test_model.py
-------------------
Tests for model training, evaluation, prediction, and registry operations.
All MLflow calls write to a temporary local directory — no shared mlruns.

Run with:
    pytest tests/test_model.py -v
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_cfg(tmp_path):
    """Minimal config dict that points MLflow and data dirs at tmp_path."""
    return {
        "data": {
            "ticker":       "TEST",
            "start_date":   "2018-01-01",
            "end_date":     "2023-12-31",
            "train_split":  0.70,
            "val_split":    0.15,
            "raw_dir":      str(tmp_path / "raw"),
            "interim_dir":  str(tmp_path / "interim"),
            "processed_dir": str(tmp_path / "processed"),
            "predictions_dir": str(tmp_path / "predictions"),
        },
        "features": {
            "target_column": "target",
            "price_column":  "Close",
            "moving_average_windows": [5, 20],
            "rsi_period":    14,
            "volatility_window": 10,
            "lag_days":      [1, 2, 3, 5],
        },
        "model": {
            "name": "RandomForestClassifier",
            "params": {
                "n_estimators":      10,    # small for fast tests — keep suite fast
                "max_depth":          5,
                "min_samples_split":  5,
                "min_samples_leaf":   1,    # matches config.yaml
                "class_weight":      "balanced",  # matches config.yaml
                "random_state":      42,
            },
        },
        "mlflow": {
            "tracking_uri":   str(tmp_path / "mlruns"),
            "experiment_name": "test-experiment",
        },
        "api": {
            "host":          "0.0.0.0",
            "port":          8000,
            "model_version": "Production",
        },
    }


@pytest.fixture
def features_csv(tmp_path, minimal_cfg):
    """
    Synthetic feature matrix CSV that mirrors the real pipeline output.
    500 rows, 22 feature columns + 1 target column.
    """
    np.random.seed(42)
    n = 500
    data = {f"feat_{i}": np.random.randn(n) for i in range(22)}
    data["target"] = np.random.randint(0, 2, n)
    df = pd.DataFrame(data, index=pd.date_range("2018-01-01", periods=n, freq="B"))
    df.index.name = "Date"

    processed_dir = Path(minimal_cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    csv_path = processed_dir / "TEST_features_20240101.csv"
    df.to_csv(csv_path)
    return csv_path


@pytest.fixture
def trained_run(features_csv, minimal_cfg, tmp_path, monkeypatch):
    """
    Run train() once and return (model, run_id).
    Each test that needs a trained model uses this fixture.
    """
    # Redirect artifact logging to tmp_path
    monkeypatch.chdir(tmp_path)
    (tmp_path / "artifacts" / "metrics").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts" / "logs").mkdir(parents=True, exist_ok=True)

    from src.models.train import train
    model, run_id = train(
        features_path = features_csv,
        cfg           = minimal_cfg,
    )
    return model, run_id, minimal_cfg


# ---------------------------------------------------------------------------
# train.py tests
# ---------------------------------------------------------------------------

class TestTrain:
    def test_returns_model_and_run_id(self, trained_run):
        model, run_id, _ = trained_run
        assert isinstance(model, RandomForestClassifier)
        assert isinstance(run_id, str) and len(run_id) == 32

    def test_mlflow_run_exists(self, trained_run):
        _, run_id, cfg = trained_run
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        client = mlflow.tracking.MlflowClient()
        run = client.get_run(run_id)
        assert run.info.run_id == run_id

    def test_metrics_logged(self, trained_run):
        _, run_id, cfg = trained_run
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        client = mlflow.tracking.MlflowClient()
        run    = client.get_run(run_id)
        keys   = run.data.metrics.keys()
        for expected in ["val_f1", "val_accuracy", "val_roc_auc", "test_f1"]:
            assert expected in keys, f"Expected metric '{expected}' not logged"

    def test_params_logged(self, trained_run):
        _, run_id, cfg = trained_run
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        client = mlflow.tracking.MlflowClient()
        run    = client.get_run(run_id)
        assert "n_estimators" in run.data.params
        assert "max_depth"    in run.data.params

    def test_model_artifact_exists(self, trained_run):
        """Verify the model was registered in the MLflow Model Registry."""
        _, run_id, cfg = trained_run
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        client = mlflow.tracking.MlflowClient()
        model_name = cfg["mlflow"]["experiment_name"]
        versions = client.search_model_versions(f"name='{model_name}'")
        run_ids = [v.run_id for v in versions]
        assert run_id in run_ids, f"Run {run_id} not found in registry versions: {run_ids}" 

    def test_confusion_matrix_saved(self, trained_run, tmp_path):
        cm_path = tmp_path / "artifacts" / "metrics" / "confusion_matrix_val.json"
        assert cm_path.exists(), "Confusion matrix JSON was not written"
        with open(cm_path) as f:
            cm = json.load(f)
        assert "matrix" in cm

    def test_feature_importances_saved(self, trained_run, tmp_path):
        fi_path = tmp_path / "artifacts" / "metrics" / "feature_importances.csv"
        assert fi_path.exists(), "Feature importances CSV was not written"
        fi = pd.read_csv(fi_path, index_col=0)
        assert "importance" in fi.columns
        assert len(fi) == 22   # matches our synthetic feature count


# ---------------------------------------------------------------------------
# evaluate.py tests
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_evaluate_returns_metrics(self, trained_run, features_csv):
        _, run_id, cfg = trained_run
        from src.models.evaluate import evaluate
        metrics = evaluate(
            model_uri     = f"runs:/{run_id}/model",
            features_path = features_csv,
            split         = "val",
            cfg           = cfg,
        )
        for key in ["accuracy", "f1", "precision", "recall", "roc_auc"]:
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

    def test_evaluate_writes_report(self, trained_run, features_csv, tmp_path):
        _, run_id, cfg = trained_run
        from src.models.evaluate import evaluate
        evaluate(
            model_uri     = f"runs:/{run_id}/model",
            features_path = features_csv,
            split         = "test",
            cfg           = cfg,
        )
        report_path = tmp_path / "artifacts" / "metrics" / "eval_report_test.json"
        assert report_path.exists()

    def test_evaluate_f1_gate_raises(self, trained_run, features_csv):
        _, run_id, cfg = trained_run
        from src.models.evaluate import evaluate
        with pytest.raises(AssertionError, match="below required threshold"):
            evaluate(
                model_uri     = f"runs:/{run_id}/model",
                features_path = features_csv,
                split         = "val",
                cfg           = cfg,
                min_f1        = 0.9999,   # impossible threshold
            )

    def test_invalid_split_raises(self, trained_run, features_csv):
        _, run_id, cfg = trained_run
        from src.models.evaluate import evaluate
        with pytest.raises(ValueError, match="split must be one of"):
            evaluate(
                model_uri     = f"runs:/{run_id}/model",
                features_path = features_csv,
                split         = "invalid",
                cfg           = cfg,
            )


# ---------------------------------------------------------------------------
# predict.py tests
# ---------------------------------------------------------------------------

class TestPredict:
    def test_predict_single_returns_label(self, trained_run):
        model, run_id, cfg = trained_run
        from src.models.predict import predict_single

        dummy_features = {f"feat_{i}": float(i * 0.1) for i in range(22)}
        result = predict_single(dummy_features, model=model, cfg=cfg)

        assert result["prediction"] in [0, 1]
        assert result["label"] in ["UP", "DOWN"]
        assert 0.0 <= result["probability_up"] <= 1.0
        assert abs(result["probability_up"] + result["probability_down"] - 1.0) < 1e-9

    def test_predict_batch_saves_csv(self, trained_run, features_csv, tmp_path):
        model, _, cfg = trained_run
        from src.models.predict import predict_batch

        results = predict_batch(
            features_path = features_csv,
            model         = model,
            cfg           = cfg,
            output_dir    = tmp_path / "predictions",
        )
        assert "predicted_label" in results.columns
        assert "probability_up"  in results.columns
        assert len(results) > 0

        saved = list((tmp_path / "predictions").glob("predictions_*.csv"))
        assert len(saved) == 1

    def test_predict_batch_labels_binary(self, trained_run, features_csv, tmp_path):
        model, _, cfg = trained_run
        from src.models.predict import predict_batch

        results = predict_batch(
            features_path = features_csv,
            model         = model,
            cfg           = cfg,
            output_dir    = tmp_path / "predictions2",
        )
        assert set(results["predicted_label"].unique()).issubset({0, 1})


# ---------------------------------------------------------------------------
# registry.py tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_list_versions_empty_before_registration(self, minimal_cfg):
        from src.models.registry import list_versions
        # Nothing registered yet in the temp mlruns
        versions = list_versions(minimal_cfg)
        assert isinstance(versions, list)

    def test_promote_and_list(self, trained_run):
        _, run_id, cfg = trained_run
        from src.models.registry import list_versions, promote

        promote(run_id, stage="Staging", cfg=cfg)
        versions = list_versions(cfg)

        stages = [v["stage"] for v in versions]
        assert "Staging" in stages

    def test_rollback_no_staging_returns_false(self, minimal_cfg):
        from src.models.registry import rollback
        # Fresh temp mlruns — no Staging version exists
        result = rollback(minimal_cfg)
        assert result is False