#!/usr/bin/env bash
# scripts/run_retrain.sh
# ─────────────────────────────────────────────────────────────────────────────
# Checks drift + accuracy triggers and retrains if needed.
#
# Usage:
#   ./scripts/run_retrain.sh                    # check triggers, retrain if needed
#   ./scripts/run_retrain.sh --force            # retrain unconditionally
#   ./scripts/run_retrain.sh --dry-run          # check triggers only
#   ./scripts/run_retrain.sh --skip-data-pipeline  # retrain without re-ingesting
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -d ".venv" ]]; then source .venv/bin/activate; fi

mkdir -p artifacts/logs

echo "==========================================="
echo "  Retraining Pipeline"
echo "==========================================="
echo ""

python -m src.pipelines.retrain_pipeline "$@"

echo ""
echo "==========================================="
echo "  Done. Check artifacts/retrain_history.json"
echo "  for a log of all retraining events."
echo "==========================================="
