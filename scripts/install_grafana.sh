#!/usr/bin/env bash
# scripts/install_grafana.sh
# Installs AND starts Grafana with full debug output at every step.
# Usage:
#   chmod +x scripts/install_grafana.sh
#   ./scripts/install_grafana.sh --port 3001 --prometheus-port 9091

cd "$(dirname "$0")/.."

GRAFANA_PORT=3000
PROMETHEUS_PORT=9091
GRAFANA_VERSION="10.4.1"
GRAFANA_DIR=".grafana"
GRAFANA_TAR="/tmp/grafana-${GRAFANA_VERSION}.linux-amd64.tar.gz"
GRAFANA_URL="https://dl.grafana.com/oss/release/grafana-${GRAFANA_VERSION}.linux-amd64.tar.gz"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)             GRAFANA_PORT="$2";    shift 2 ;;
        --prometheus-port)  PROMETHEUS_PORT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo ""
echo "====== STEP 1: Download ======"
if [[ -f "$GRAFANA_TAR" ]]; then
    echo "Already downloaded: $GRAFANA_TAR ($(du -sh $GRAFANA_TAR | cut -f1))"
else
    echo "Downloading from: $GRAFANA_URL"
    curl -L "$GRAFANA_URL" -o "$GRAFANA_TAR"
    echo "Download complete: $(du -sh $GRAFANA_TAR | cut -f1)"
fi

echo ""
echo "====== STEP 2: Inspect tar ======"
echo "First 5 entries in tar:"
tar -tzf "$GRAFANA_TAR" | head -5
EXTRACTED=$(tar -tzf "$GRAFANA_TAR" | head -1 | cut -d/ -f1)
echo "Root folder inside tar: '$EXTRACTED'"

echo ""
echo "====== STEP 3: Extract ======"
rm -rf "/tmp/${EXTRACTED}"
tar -xzf "$GRAFANA_TAR" -C /tmp/
echo "Extracted to: /tmp/${EXTRACTED}"
ls "/tmp/${EXTRACTED}/" | head -10

echo ""
echo "====== STEP 4: Copy to .grafana ======"
rm -rf "${GRAFANA_DIR}"
mkdir -p "${GRAFANA_DIR}"
cp -r "/tmp/${EXTRACTED}/." "${GRAFANA_DIR}/"
echo "Copied. Contents of ${GRAFANA_DIR}/bin/:"
ls "${GRAFANA_DIR}/bin/"

echo ""
echo "====== STEP 5: Find binary ======"
GRAFANA_BIN=""
for candidate in \
    "${GRAFANA_DIR}/bin/grafana" \
    "${GRAFANA_DIR}/bin/grafana-server"; do
    if [[ -f "$candidate" ]]; then
        echo "Found: $candidate"
        GRAFANA_BIN="$candidate"
        break
    fi
done

if [[ -z "$GRAFANA_BIN" ]]; then
    echo "ERROR: No grafana binary found. All files in bin/:"
    ls -la "${GRAFANA_DIR}/bin/"
    exit 1
fi

echo ""
echo "====== STEP 6: Provisioning ======"
mkdir -p "${GRAFANA_DIR}/conf/provisioning/datasources"
mkdir -p "${GRAFANA_DIR}/conf/provisioning/dashboards"
mkdir -p "${GRAFANA_DIR}/data"
mkdir -p "${GRAFANA_DIR}/logs"
mkdir -p "${GRAFANA_DIR}/plugins"

cat > "${GRAFANA_DIR}/conf/provisioning/datasources/prometheus.yml" << DSEOF
# yaml-language-server: \$schema=false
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

echo "Provisioning files written."

echo ""
echo "====== STEP 7: Start Grafana ======"
echo "Binary  : $GRAFANA_BIN"
echo "Port    : $GRAFANA_PORT"
echo "Prom URL: http://localhost:$PROMETHEUS_PORT"
echo ""
echo "Grafana UI → http://localhost:${GRAFANA_PORT}"
echo "Login     → admin / admin"
echo "Press Ctrl+C to stop"
echo ""

export GF_PATHS_DATA="${GRAFANA_DIR}/data"
export GF_PATHS_LOGS="${GRAFANA_DIR}/logs"
export GF_PATHS_PLUGINS="${GRAFANA_DIR}/plugins"
export GF_PATHS_PROVISIONING="${GRAFANA_DIR}/conf/provisioning"
export GF_SERVER_HTTP_PORT="${GRAFANA_PORT}"
export GF_SECURITY_ADMIN_PASSWORD="admin"
export GF_USERS_ALLOW_SIGN_UP="false"

# Try 'grafana server' (v10+ style), fall back to 'grafana-server' (older style)
if [[ "$(basename $GRAFANA_BIN)" == "grafana" ]]; then
    exec "$GRAFANA_BIN" server --homepath="${GRAFANA_DIR}"
else
    exec "$GRAFANA_BIN" \
        --homepath="${GRAFANA_DIR}" \
        --config="${GRAFANA_DIR}/conf/defaults.ini"
fi