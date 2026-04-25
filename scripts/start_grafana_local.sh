#!/usr/bin/env bash
# scripts/start_grafana_local.sh
# ─────────────────────────────────────────────────────────────────────────────
# Downloads and runs Grafana as a local binary — no Docker required.
# Auto-provisions the Prometheus datasource and the MLOps dashboard.
#
# Usage:
#   chmod +x scripts/start_grafana_local.sh
#   ./scripts/start_grafana_local.sh
#
# After running:
#   Grafana UI  → http://localhost:3000
#   Login       → admin / admin
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")/.."

GRAFANA_VERSION="10.4.1"
GRAFANA_DIR=".grafana"
GRAFANA_TAR="grafana-${GRAFANA_VERSION}.linux-amd64.tar.gz"
GRAFANA_URL="https://dl.grafana.com/oss/release/${GRAFANA_TAR}"

# ── Download if not already present ──────────────────────────────────────────
if [[ ! -f "${GRAFANA_DIR}/bin/grafana-server" ]]; then
    echo "Downloading Grafana v${GRAFANA_VERSION}..."
    mkdir -p "${GRAFANA_DIR}"
    curl -L "${GRAFANA_URL}" -o "/tmp/${GRAFANA_TAR}"
    tar -xzf "/tmp/${GRAFANA_TAR}" -C "/tmp/"
    cp -r "/tmp/grafana-${GRAFANA_VERSION}/"* "${GRAFANA_DIR}/"
    echo "[✓] Grafana downloaded → ${GRAFANA_DIR}/"
else
    echo "[✓] Grafana already present."
fi

# ── Create local config that points provisioning to our docker/ folder ────────
mkdir -p "${GRAFANA_DIR}/conf/provisioning/datasources"
mkdir -p "${GRAFANA_DIR}/conf/provisioning/dashboards"
mkdir -p "${GRAFANA_DIR}/data"
mkdir -p "${GRAFANA_DIR}/logs"

# Datasource: point to local Prometheus
cat > "${GRAFANA_DIR}/conf/provisioning/datasources/prometheus.yml" << 'DSEOF'
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://localhost:9090
    isDefault: true
    editable: false
DSEOF

# Dashboard provider: load our dashboard JSON
cat > "${GRAFANA_DIR}/conf/provisioning/dashboards/provider.yml" << 'DBEOF'
apiVersion: 1
providers:
  - name: "Stock Price Prediction"
    orgId: 1
    folder: "MLOps"
    type: file
    disableDeletion: false
    updateIntervalSeconds: 30
    options:
      path: DASHBOARD_PATH_PLACEHOLDER
DBEOF

# Replace placeholder with actual absolute path
DASHBOARD_PATH="$(pwd)/docker/grafana/provisioning/dashboards"
sed -i "s|DASHBOARD_PATH_PLACEHOLDER|${DASHBOARD_PATH}|g" \
    "${GRAFANA_DIR}/conf/provisioning/dashboards/provider.yml"

echo ""
echo "==========================================="
echo "  Starting Grafana on http://localhost:3000"
echo "  Login: admin / admin"
echo ""
echo "  Make sure Prometheus is running first:"
echo "    ./scripts/start_prometheus_local.sh"
echo ""
echo "  Press Ctrl+C to stop"
echo "==========================================="
echo ""

GF_PATHS_DATA="${GRAFANA_DIR}/data" \
GF_PATHS_LOGS="${GRAFANA_DIR}/logs" \
GF_PATHS_PLUGINS="${GRAFANA_DIR}/plugins" \
GF_PATHS_PROVISIONING="${GRAFANA_DIR}/conf/provisioning" \
GF_SERVER_HTTP_PORT="3000" \
GF_SECURITY_ADMIN_PASSWORD="admin" \
GF_USERS_ALLOW_SIGN_UP="false" \
"${GRAFANA_DIR}/bin/grafana-server" \
    --homepath="${GRAFANA_DIR}" \
    --config="${GRAFANA_DIR}/conf/defaults.ini"
