#!/usr/bin/env bash
# scripts/start_prometheus_local.sh
# ─────────────────────────────────────────────────────────────────────────────
# Downloads and runs Prometheus as a local binary — no Docker required.
#
# Usage:
#   ./scripts/start_prometheus_local.sh                   # default port 9091
#   ./scripts/start_prometheus_local.sh --port 9093       # custom port
#   ./scripts/start_prometheus_local.sh --metrics-port 8003 --port 9093
#
# After running:
#   Prometheus UI  → http://localhost:<PORT>
#   Alerts         → http://localhost:<PORT>/alerts
#   Targets        → http://localhost:<PORT>/targets
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")/.."

# ── Defaults ──────────────────────────────────────────────────────────────────
PROM_PORT=9091          # default: 9091 to avoid clashing with existing 9090
METRICS_PORT=8001       # port where python -m src.monitoring.metrics runs
PROM_VERSION="2.51.0"
INSTALL_DIR=".prometheus"
PROM_TAR="prometheus-${PROM_VERSION}.linux-amd64.tar.gz"
PROM_URL="https://github.com/prometheus/prometheus/releases/download/v${PROM_VERSION}/${PROM_TAR}"

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)           PROM_PORT="$2";    shift 2 ;;
        --metrics-port)   METRICS_PORT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Check port is free ────────────────────────────────────────────────────────
if (echo >/dev/tcp/localhost/$PROM_PORT) 2>/dev/null; then
    echo "ERROR: Port $PROM_PORT is already in use."
    echo "       Pick a different port: --port 9092"
    exit 1
fi

# ── Download if not already present ──────────────────────────────────────────
if [[ ! -f "${INSTALL_DIR}/prometheus" ]]; then
    echo "Downloading Prometheus v${PROM_VERSION}..."
    mkdir -p "${INSTALL_DIR}"
    curl -L "${PROM_URL}" -o "/tmp/${PROM_TAR}"
    # Find actual extracted folder name (handles any version format)
    EXTRACTED=$(tar -tzf "/tmp/${PROM_TAR}" | head -1 | cut -d/ -f1)
    echo "Extracting ${EXTRACTED}..."
    tar -xzf "/tmp/${PROM_TAR}" -C "/tmp/"
    cp "/tmp/${EXTRACTED}/prometheus" "${INSTALL_DIR}/"
    cp "/tmp/${EXTRACTED}/promtool"   "${INSTALL_DIR}/"
    echo "[✓] Prometheus installed → ${INSTALL_DIR}/prometheus"
else
    echo "[✓] Prometheus already present."
fi

# ── Write local prometheus config ─────────────────────────────────────────────
# Uses localhost instead of Docker service names
mkdir -p "${INSTALL_DIR}"
cat > "${INSTALL_DIR}/prometheus_local.yml" << PROMEOF
global:
  scrape_interval:     15s
  evaluation_interval: 15s

rule_files:
  - "alert_rules_local.yml"

scrape_configs:
  - job_name: "stock-monitoring"
    static_configs:
      - targets: ["localhost:${METRICS_PORT}"]

  - job_name: "prometheus"
    static_configs:
      - targets: ["localhost:${PROM_PORT}"]
PROMEOF

# Copy alert rules
cp docker/alert_rules.yml "${INSTALL_DIR}/alert_rules_local.yml"

echo ""
echo "==========================================="
echo "  Prometheus → http://localhost:${PROM_PORT}"
echo "  Alerts     → http://localhost:${PROM_PORT}/alerts"
echo "  Targets    → http://localhost:${PROM_PORT}/targets"
echo ""
echo "  Scraping metrics exporter on port ${METRICS_PORT}"
echo "  Make sure it is running:"
echo "    python -m src.monitoring.metrics --port ${METRICS_PORT}"
echo ""
echo "  Press Ctrl+C to stop"
echo "==========================================="
echo ""

"${INSTALL_DIR}/prometheus" \
    --config.file="${INSTALL_DIR}/prometheus_local.yml" \
    --storage.tsdb.path="${INSTALL_DIR}/data" \
    --storage.tsdb.retention.time=7d \
    --web.listen-address="0.0.0.0:${PROM_PORT}"
