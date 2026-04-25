"""
scripts/simulate_predictions.py
--------------------------------
Populates the prediction log (data/predictions/prediction_log.jsonl)
with synthetic requests so drift detection and Grafana panels have data.

Two modes:
  --mode normal   : samples from the training baseline (no drift)
  --mode drift    : shifts feature means to simulate distributional drift

Usage:
    python scripts/simulate_predictions.py --n 200 --mode normal
    python scripts/simulate_predictions.py --n 200 --mode drift
    python scripts/simulate_predictions.py --n 200 --mode drift --label   # add ground truth
"""

import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

# ── Make src importable when run directly ────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("simulate_predictions")

FEATURE_NAMES = [
    "log_return", "pct_return",
    "sma_5", "close_to_sma_5", "sma_20", "close_to_sma_20",
    "rsi", "macd_line", "macd_signal", "macd_hist",
    "bb_upper", "bb_mid", "bb_lower", "bb_width",
    "atr", "volatility",
    "volume_sma_5", "volume_ratio",
    "log_return_lag1", "log_return_lag2", "log_return_lag3", "log_return_lag5",
]

# Approximate baseline statistics for each feature (mirrors real AAPL data)
FEATURE_STATS = {
    "log_return":       (0.001,  0.015),
    "pct_return":       (0.001,  0.015),
    "sma_5":            (182.0,  20.0),
    "close_to_sma_5":   (0.000,  0.012),
    "sma_20":           (180.0,  22.0),
    "close_to_sma_20":  (0.005,  0.020),
    "rsi":              (52.0,   14.0),
    "macd_line":        (0.5,    1.5),
    "macd_signal":      (0.4,    1.3),
    "macd_hist":        (0.1,    0.5),
    "bb_upper":         (192.0,  22.0),
    "bb_mid":           (180.0,  21.0),
    "bb_lower":         (168.0,  20.0),
    "bb_width":         (0.13,   0.04),
    "atr":              (3.5,    1.0),
    "volatility":       (0.22,   0.06),
    "volume_sma_5":     (55e6,   15e6),
    "volume_ratio":     (1.0,    0.3),
    "log_return_lag1":  (0.001,  0.015),
    "log_return_lag2":  (0.001,  0.015),
    "log_return_lag3":  (0.001,  0.015),
    "log_return_lag5":  (0.001,  0.015),
}

# Drift shifts (mode=drift multiplies mean by this factor)
DRIFT_SHIFTS = {
    "log_return":      -3.0,   # strong negative drift
    "rsi":             -0.5,   # RSI drops (oversold)
    "volatility":       2.5,   # volatility spikes
    "volume_ratio":     1.8,   # volume surge
}


def generate_features(mode: str, rng: np.random.Generator) -> dict:
    features = {}
    for name, (mean, std) in FEATURE_STATS.items():
        if mode == "drift" and name in DRIFT_SHIFTS:
            shifted_mean = mean * DRIFT_SHIFTS[name]
        else:
            shifted_mean = mean
        val = float(rng.normal(shifted_mean, std))
        # Clip RSI to valid range
        if name == "rsi":
            val = float(np.clip(val, 0.0, 100.0))
        features[name] = val
    return features


def simulate(n: int, mode: str, add_labels: bool, log_path: Path, seed: int = 42):
    rng = np.random.default_rng(seed)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    base_time = datetime.now(timezone.utc) - timedelta(minutes=n)

    records_written = 0
    with open(log_path, "a") as fh:
        for i in range(n):
            features  = generate_features(mode, rng)
            prob_up   = float(rng.uniform(0.3, 0.7))
            prediction = 1 if prob_up >= 0.5 else 0
            # Simulate 60% accurate ground truth if labels requested
            ground_truth = None
            if add_labels:
                correct      = rng.random() < 0.60
                ground_truth = prediction if correct else (1 - prediction)

            record = {
                "timestamp":       (base_time + timedelta(minutes=i)).isoformat(),
                "features":        features,
                "prediction":      prediction,
                "probability_up":  prob_up,
                "probability_down": 1.0 - prob_up,
                "model_version":   "Production",
                "ground_truth":    ground_truth,
            }
            fh.write(json.dumps(record) + "\n")
            records_written += 1

    logger.info(
        f"Wrote {records_written} records to {log_path} "
        f"(mode={mode}, labels={add_labels})"
    )
    return records_written


def main():
    parser = argparse.ArgumentParser(
        description="Simulate prediction log entries for drift detection testing."
    )
    parser.add_argument("--n",      type=int, default=200,
                        help="Number of records to generate (default: 200)")
    parser.add_argument("--mode",   type=str, default="normal",
                        choices=["normal", "drift"],
                        help="'normal' = on-baseline, 'drift' = shifted distribution")
    parser.add_argument("--label",  action="store_true",
                        help="Add ground_truth labels (simulates 60%% accuracy)")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    log_path = Path(cfg["data"]["predictions_dir"]) / "prediction_log.jsonl"

    n = simulate(args.n, args.mode, args.label, log_path, args.seed)
    print(f"[simulate] {n} records written → {log_path}")
    print(f"[simulate] Now run: python -m src.monitoring.drift")


if __name__ == "__main__":
    main()
