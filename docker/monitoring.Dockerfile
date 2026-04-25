# docker/monitoring.Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Lightweight sidecar that exposes a Prometheus /metrics endpoint by scraping
# the prediction log and computing drift + error-rate metrics.
# Grafana reads from Prometheus; Prometheus scrapes this service.
#
# Build context: project root
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="mlops-course"
LABEL service="stock-price-prediction-monitoring"

WORKDIR /app

RUN pip install --no-cache-dir \
        prometheus-client \
        pandas \
        numpy \
        scipy \
        pyyaml

COPY src/     ./src/
COPY configs/ ./configs/

RUN mkdir -p data/predictions artifacts/drift_baseline artifacts/logs

EXPOSE 8001

CMD ["python", "-m", "src.monitoring.metrics"]
