#!/usr/bin/env bash
# scripts/run_data_pipeline.sh
# ─────────────────────────────────────────────────────────────────────────────
# One-command entry point for Part A + Part B of the MLOps assignment.
# Runs: ingest → validate → clean → feature engineering → drift baseline
#
# Usage:
#   chmod +x scripts/run_data_pipeline.sh
#   ./scripts/run_data_pipeline.sh              # full run (fetches fresh data)
#   ./scripts/run_data_pipeline.sh --skip-ingest  # reprocess existing raw data
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail   # exit on error, undefined var, or pipe failure

SKIP_INGEST=""
if [[ "${1:-}" == "--skip-ingest" ]]; then
    SKIP_INGEST="--skip-ingest"
fi

echo "==========================================="
echo "  Stock Price Prediction — Data Pipeline   "
echo "==========================================="

# Ensure we're running from the project root
cd "$(dirname "$0")/.."

# Activate virtual environment if it exists
if [[ -d ".venv" ]]; then
    source .venv/bin/activate
    echo "[✓] Virtual environment activated"
fi

# Create log directory
mkdir -p artifacts/logs

echo ""
echo "Running full data pipeline..."
python -m src.pipelines.data_pipeline $SKIP_INGEST

echo ""
echo "==========================================="
echo "  Pipeline complete!                        "
echo "  Outputs:"
echo "    data/raw/          — raw OHLCV CSV"
echo "    data/interim/      — cleaned CSV"
echo "    data/processed/    — feature matrix"
echo "    artifacts/         — validation report + drift baseline"
echo "==========================================="
