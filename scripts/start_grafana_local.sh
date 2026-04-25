#!/usr/bin/env bash
# scripts/start_grafana_local.sh
# ─────────────────────────────────────────────────────────────────────────────
# Downloads and runs Grafana as a local binary — no Docker required.
#
# Usage:
#   ./scripts/start_grafana_local.sh                        # default port 3000
#   ./scripts/start_grafana_local.sh --port 3001            # custom port
#   ./scripts/start_grafana_local.sh --port 3001 --prometheus-port 9091
#
# Grafana UI → http://localhost:<PORT>   (admin / admin)
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")/.."

# ── Defaults ──────────────────────────────────────────────────────────────────
GRAFANA_PORT=3000
PROMETHEUS_PORT=9091    # must match whatever port Prometheus is running on
GRAFANA_VERSION="10.4.1"
GRAFANA_DIR=".grafana"
GRAFANA_TAR="grafana-${GRAFANA_VERSION}.linux-amd64.tar.gz"
GRAFANA_URL="https://dl.grafana.com/oss/release/${GRAFANA_TAR}"

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)             GRAFANA_PORT="$2";     shift 2 ;;
        --prometheus-port)  PROMETHEUS_PORT="$2";  shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Check port is free ────────────────────────────────────────────────────────
if (echo >/dev/tcp/localhost/$GRAFANA_PORT) 2>/dev/null; then
    echo "ERROR: Port $GRAFANA_PORT is already in use."
    echo "       Pick a different port: --port 3001"
    exit 1
fi

# ── Download if not already present ──────────────────────────────────────────
if [[ ! -f "${GRAFANA_DIR}/bin/grafana-server" ]] && \
   [[ ! -f "${GRAFANA_DIR}/bin/grafana" ]]; then
    echo "Downloading Grafana v${GRAFANA_VERSION}..."
    mkdir -p "${GRAFANA_DIR}"
    curl -L "${GRAFANA_URL}" -o "/tmp/${GRAFANA_TAR}"

    # Detect actual extracted directory name robustly
    EXTRACTED=$(tar -tzf "/tmp/${GRAFANA_TAR}" | head -1 | cut -d/ -f1)
    echo "Extracting ${EXTRACTED}..."
    tar -xzf "/tmp/${GRAFANA_TAR}" -C "/tmp/"

    if [[ ! -d "/tmp/${EXTRACTED}" ]]; then
        echo "ERROR: Could not find extracted dir /tmp/${EXTRACTED}"
        echo "Contents of /tmp:"
        ls /tmp | grep -i graf
        exit 1
    fi

    cp -r "/tmp/${EXTRACTED}/." "${GRAFANA_DIR}/"
    echo "[✓] Grafana installed → ${GRAFANA_DIR}/"
else
    echo "[✓] Grafana already present."
fi

# ── Provisioning directories ──────────────────────────────────────────────────
mkdir -p "${GRAFANA_DIR}/conf/provisioning/datasources"
mkdir -p "${GRAFANA_DIR}/conf/provisioning/dashboards"
mkdir -p "${GRAFANA_DIR}/data"
mkdir -p "${GRAFANA_DIR}/logs"
mkdir -p "${GRAFANA_DIR}/plugins"

# ── Datasource: point to local Prometheus ─────────────────────────────────────
cat > "${GRAFANA_DIR}/conf/provisioning/datasources/prometheus.yml" << DSEOF
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://localhost:${PROMETHEUS_PORT}
    isDefault: true
    uid: prometheus
    editable: false
DSEOF

# ── Dashboard provider ────────────────────────────────────────────────────────
DASHBOARD_PATH="$(pwd)/docker/grafana/provisioning/dashboards"
cat > "${GRAFANA_DIR}/conf/provisioning/dashboards/provider.yml" << DBEOF
apiVersion: 1
providers:
  - name: "Stock Price Prediction"
    orgId: 1
    folder: "MLOps"
    type: file
    disableDeletion: false
    updateIntervalSeconds: 30
    options:
      path: ${DASHBOARD_PATH}
DBEOF

echo ""
echo "==========================================="
echo "  Grafana   → http://localhost:${GRAFANA_PORT}"
echo "  Login:      admin / admin"
echo "  Prometheus → http://localhost:${PROMETHEUS_PORT}"
echo ""
echo "  Press Ctrl+C to stop"
echo "==========================================="
echo ""

# Try new binary name first (grafana), then fall back to grafana-server
GRAFANA_BIN=""
if [[ -f "${GRAFANA_DIR}/bin/grafana" ]]; then
    GRAFANA_BIN="${GRAFANA_DIR}/bin/grafana"
    GF_PATHS_DATA="${GRAFANA_DIR}/data" \
    GF_PATHS_LOGS="${GRAFANA_DIR}/logs" \
    GF_PATHS_PLUGINS="${GRAFANA_DIR}/plugins" \
    GF_PATHS_PROVISIONING="${GRAFANA_DIR}/conf/provisioning" \
    GF_SERVER_HTTP_PORT="${GRAFANA_PORT}" \
    GF_SECURITY_ADMIN_PASSWORD="admin" \
    GF_USERS_ALLOW_SIGN_UP="false" \
    "${GRAFANA_BIN}" server --homepath="${GRAFANA_DIR}"
else
    GRAFANA_BIN="${GRAFANA_DIR}/bin/grafana-server"
    GF_PATHS_DATA="${GRAFANA_DIR}/data" \
    GF_PATHS_LOGS="${GRAFANA_DIR}/logs" \
    GF_PATHS_PLUGINS="${GRAFANA_DIR}/plugins" \
    GF_PATHS_PROVISIONING="${GRAFANA_DIR}/conf/provisioning" \
    GF_SERVER_HTTP_PORT="${GRAFANA_PORT}" \
    GF_SECURITY_ADMIN_PASSWORD="admin" \
    GF_USERS_ALLOW_SIGN_UP="false" \
    "${GRAFANA_BIN}" \
        --homepath="${GRAFANA_DIR}" \
        --config="${GRAFANA_DIR}/conf/defaults.ini"
fi
