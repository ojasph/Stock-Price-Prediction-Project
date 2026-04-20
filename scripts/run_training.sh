#!/usr/bin/env bash
# scripts/run_training.sh
# ─────────────────────────────────────────────────────────────────────────────
# Runs the full model training pipeline (Part C).
# Trains → evaluates (val gate) → promotes to Staging.
# Pass --auto-promote to also push straight to Production.
#
# Usage:
#   chmod +x scripts/run_training.sh
#   ./scripts/run_training.sh
#   ./scripts/run_training.sh --auto-promote
#   ./scripts/run_training.sh --min-f1 0.55 --auto-promote
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -d ".venv" ]]; then
    source .venv/bin/activate
fi

mkdir -p artifacts/logs artifacts/metrics

echo "==========================================="
echo "  Stock Price Prediction — Training Pipeline"
echo "==========================================="
echo ""

python -m src.pipelines.training_pipeline "$@"

echo ""
echo "==========================================="
echo "  Training complete!"
echo "  View results:  mlflow ui"
echo "==========================================="
