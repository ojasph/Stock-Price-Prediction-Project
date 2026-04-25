# docker/training.Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Image used to run the data pipeline and model training in an isolated,
# reproducible environment.  Guarantees environment parity (guideline III).
#
# Build context: project root
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="mlops-course"
LABEL service="stock-price-prediction-training"

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY src/     ./src/
COPY configs/ ./configs/
COPY dvc.yaml ./

# ── Directories (bind-mounted from host in docker-compose) ───────────────────
RUN mkdir -p data/{raw,interim,processed,predictions} \
             artifacts/{logs,metrics,drift_baseline} \
             mlruns

# ── Default command: run full pipeline (data + training) ─────────────────────
CMD ["python", "-m", "src.pipelines.training_pipeline", "--auto-promote"]
