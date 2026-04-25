# docker/api.Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Production image for the FastAPI prediction service.
#
# Build context: project root  (docker build -f docker/api.Dockerfile .)
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Metadata
LABEL maintainer="mlops-course"
LABEL service="stock-price-prediction-api"

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir \
        fastapi \
        uvicorn[standard] \
        pydantic \
        mlflow \
        scikit-learn \
        pandas \
        numpy \
        pyyaml \
        prometheus-client

# ── Application code ──────────────────────────────────────────────────────────
COPY src/       ./src/
COPY configs/   ./configs/

# ── Runtime directories (mounted as volumes in docker-compose) ────────────────
RUN mkdir -p mlruns artifacts/logs data/predictions

# ── Non-root user for security ────────────────────────────────────────────────
RUN useradd -m -u 1001 appuser && chown -R appuser /app
USER appuser

# ── Health check (Docker engine polls this every 30 s) ───────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Start server ──────────────────────────────────────────────────────────────
CMD ["uvicorn", "src.api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
