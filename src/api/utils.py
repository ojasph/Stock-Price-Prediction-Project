"""
api/utils.py
------------
Utility helpers for the API layer:
  • PredictionLogger  — appends every request + response to a JSONL log file
                        (the "ground truth feedback loop" required by Part E)
  • get_model_uri     — resolves the MLflow model URI from config
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PREDICTION_LOG = Path("data/predictions/prediction_log.jsonl")


class PredictionLogger:
    """
    Appends one JSON record per prediction to a JSONL file.

    Each record contains:
      - timestamp (UTC ISO-8601)
      - input features
      - prediction output (label + probabilities)
      - model_version
      - optional ground_truth (filled in later by the feedback loop)

    The file is opened in append mode so it survives restarts.
    """

    def __init__(self, log_path: Path = _PREDICTION_LOG):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        features: dict,
        prediction: int,
        probability_up: float,
        probability_down: float,
        model_version: str,
        ground_truth: int | None = None,
    ) -> None:
        """Append one prediction record to the JSONL log."""
        record = {
            "timestamp":       datetime.now(timezone.utc).isoformat(),
            "features":        features,
            "prediction":      prediction,
            "probability_up":  probability_up,
            "probability_down": probability_down,
            "model_version":   model_version,
            "ground_truth":    ground_truth,   # None until actual outcome is known
        }
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(record) + "\n")


def get_model_uri(cfg: dict | None = None) -> str:
    """
    Build the MLflow model URI from config.

    Returns e.g. "models:/stock-price-prediction/Production"
    """
    if cfg is None:
        cfg = load_config()
    experiment = cfg["mlflow"]["experiment_name"]
    version    = cfg["api"]["model_version"]
    return f"models:/{experiment}/{version}"


def load_prediction_log(log_path: Path = _PREDICTION_LOG) -> list[dict]:
    """Read all records from the JSONL prediction log."""
    if not log_path.exists():
        return []
    records = []
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
