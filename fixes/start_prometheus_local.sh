#!/usr/bin/env bash
# scripts/start_prometheus_local.sh
# ─────────────────────────────────────────────────────────────────────────────
# Downloads and runs Prometheus as a local binary — no Docker required.
# Prometheus will scrape your monitoring exporter on port 8001.
#
# Usage:
#   chmod +x scripts/start_prometheus_local.sh
#   ./scripts/start_prometheus_local.sh
#
# After running:
#   Prometheus UI  → http://localhost:9090
#   Alerts         → http://localhost:9090/alerts
#   Targets        → http://localhost:9090/targets
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")/.."

PROM_VERSION="2.51.0"
PROM_DIR="prometheus-${PROM_VERSION}.linux-amd64"
PROM_TAR="${PROM_DIR}.tar.gz"
PROM_URL="https://github.com/prometheus/prometheus/releases/download/v${PROM_VERSION}/${PROM_TAR}"
INSTALL_DIR=".prometheus"

# ── Download if not already present ──────────────────────────────────────────
if [[ ! -f "${INSTALL_DIR}/prometheus" ]]; then
    echo "Downloading Prometheus v${PROM_VERSION}..."
    mkdir -p "${INSTALL_DIR}"
    curl -L "${PROM_URL}" -o "/tmp/${PROM_TAR}"
    tar -xzf "/tmp/${PROM_TAR}" -C "/tmp/"
    cp "/tmp/${PROM_DIR}/prometheus" "${INSTALL_DIR}/"
    cp "/tmp/${PROM_DIR}/promtool"   "${INSTALL_DIR}/"
    echo "[✓] Prometheus downloaded → ${INSTALL_DIR}/prometheus"
else
    echo "[✓] Prometheus already present at ${INSTALL_DIR}/prometheus"
fi

# ── Write a local prometheus config that points to localhost ─────────────────
# (the docker/prometheus.yml uses 'monitoring:8001' which only works in Docker)
cat > "${INSTALL_DIR}/prometheus_local.yml" << 'PROMEOF'
global:
  scrape_interval:     15s
  evaluation_interval: 15s

rule_files:
  - "alert_rules_local.yml"

scrape_configs:
  - job_name: "stock-monitoring"
    static_configs:
      - targets: ["localhost:8001"]

  - job_name: "prometheus"
    static_configs:
      - targets: ["localhost:9090"]
PROMEOF

# Copy alert rules
cp docker/alert_rules.yml "${INSTALL_DIR}/alert_rules_local.yml"

echo ""
echo "==========================================="
echo "  Starting Prometheus on http://localhost:9090"
echo "  Scraping metrics from   http://localhost:8001/metrics"
echo ""
echo "  Make sure the monitoring exporter is running:"
echo "    python -m src.monitoring.metrics"
echo ""
echo "  Press Ctrl+C to stop"
echo "==========================================="
echo ""

"${INSTALL_DIR}/prometheus" \
    --config.file="${INSTALL_DIR}/prometheus_local.yml" \
    --storage.tsdb.path="${INSTALL_DIR}/data" \
    --storage.tsdb.retention.time=7d \
    --web.listen-address="0.0.0.0:9090"
