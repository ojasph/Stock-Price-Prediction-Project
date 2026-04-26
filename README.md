# Stock Price Prediction — MLOps Project

> End-to-end MLOps pipeline for predicting next-day stock price direction (UP / DOWN)  
> using a RandomForest classifier, MLflow, FastAPI, Prometheus, and Grafana.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Directory Structure](#2-directory-structure)
3. [Environment Setup](#3-environment-setup)
4. [Configuration](#4-configuration)
5. [Part A — Data Ingestion & Validation](#5-part-a--data-ingestion--validation)
6. [Part B — Feature Engineering](#6-part-b--feature-engineering)
7. [Part C — Model Training & MLflow](#7-part-c--model-training--mlflow)
8. [Part D — FastAPI Serving](#8-part-d--fastapi-serving)
9. [Part E — Monitoring, Drift & Retraining](#9-part-e--monitoring-drift--retraining)
10. [Running Prometheus & Grafana](#10-running-prometheus--grafana)
11. [Full Stack — Running Everything Together](#11-full-stack--running-everything-together)
12. [Docker Setup](#12-docker-setup)
13. [CI/CD — GitHub Actions](#13-cicd--github-actions)
14. [Running Tests](#14-running-tests)
15. [Port Reference](#15-port-reference)
16. [Troubleshooting](#16-troubleshooting)

---

## 1. Project Overview

| Item | Detail |
|---|---|
| **Problem** | Binary classification — will tomorrow's closing price be higher than today's? |
| **Model** | RandomForestClassifier (sklearn) |
| **ML Metric** | F1-score, ROC-AUC |
| **Business Metric** | Inference latency < 200 ms |
| **Experiment Tracking** | MLflow |
| **Data Versioning** | DVC |
| **API** | FastAPI (port 8002) |
| **Monitoring** | Prometheus (port 9091) + Grafana (port 3001) |
| **CI/CD** | GitHub Actions |
| **Cluster** | senaicluster — no cloud, no Docker required for local runs |

---

## 2. Directory Structure

```
Stock-Price-Prediction-Project/
│
├── configs/
│   └── config.yaml                  # ← Single source of truth for ALL parameters
│
├── data/
│   ├── raw/                         # Downloaded OHLCV CSVs (DVC tracked)
│   ├── interim/                     # Cleaned data
│   ├── processed/                   # Feature matrix (model input)
│   └── predictions/
│       └── prediction_log.jsonl     # Every API request logged here
│
├── src/
│   ├── data/
│   │   ├── ingest.py                # Downloads data from Yahoo Finance
│   │   ├── validate.py              # Schema + quality checks
│   │   └── schema.yaml              # Column definitions and constraints
│   │
│   ├── features/
│   │   ├── indicators.py            # RSI, MACD, Bollinger Bands, ATR, etc.
│   │   └── build_features.py        # Full feature matrix + drift baseline
│   │
│   ├── models/
│   │   ├── train.py                 # Training + MLflow logging
│   │   ├── evaluate.py              # Evaluation + CI/CD F1 gate
│   │   ├── predict.py               # Single-row and batch inference
│   │   └── registry.py              # MLflow Model Registry wrapper
│   │
│   ├── pipelines/
│   │   ├── data_pipeline.py         # Orchestrates: ingest → validate → clean → features
│   │   ├── training_pipeline.py     # Orchestrates: train → evaluate → promote
│   │   └── retrain_pipeline.py      # Triggered by drift or accuracy drop
│   │
│   ├── monitoring/
│   │   ├── metrics.py               # Prometheus metrics exporter (port 8001)
│   │   ├── drift.py                 # KS-test drift detection
│   │   └── alerting.py              # Python-side alert evaluator
│   │
│   ├── api/
│   │   ├── main.py                  # FastAPI app factory + lifespan
│   │   ├── routes.py                # GET /health  GET /ready  POST /predict
│   │   ├── schemas.py               # Pydantic request/response models
│   │   └── utils.py                 # PredictionLogger + model URI helper
│   │
│   └── utils/
│       ├── logger.py                # Centralised logger
│       └── config_loader.py         # YAML config loader
│
├── tests/
│   ├── test_data.py                 # 12 tests — ingestion & validation
│   ├── test_features.py             # 16 tests — indicators & baseline
│   ├── test_model.py                # 17 tests — train/evaluate/predict/registry
│   └── test_api.py                  # 18 tests — all API endpoints
│
├── docker/
│   ├── api.Dockerfile
│   ├── training.Dockerfile
│   ├── monitoring.Dockerfile
│   ├── prometheus.yml               # Prometheus scrape config (Docker hostnames)
│   ├── alert_rules.yml              # 5 Prometheus alerting rules
│   └── grafana/
│       └── provisioning/
│           ├── datasources/
│           │   └── prometheus.yml   # Grafana datasource → Prometheus
│           └── dashboards/
│               ├── dashboard.yml    # Grafana dashboard provider
│               └── stock_prediction.json   # 10-panel dashboard
│
├── scripts/
│   ├── run_data_pipeline.sh         # One-command: run full data pipeline
│   ├── run_training.sh              # One-command: train + promote model
│   ├── run_retrain.sh               # Check triggers, retrain if needed
│   ├── simulate_predictions.py      # Populate prediction log for testing
│   ├── start_prometheus_local.sh    # Run Prometheus binary locally
│   └── install_grafana.sh           # Download, install, and start Grafana
│
├── artifacts/
│   ├── drift_baseline/
│   │   └── stats.json               # Feature statistics from training split
│   ├── metrics/
│   │   ├── confusion_matrix_val.json
│   │   ├── confusion_matrix_test.json
│   │   ├── feature_importances.csv
│   │   └── eval_report_test.json
│   ├── retrain_history.json         # Log of every retraining event
│   └── logs/                        # Per-module log files
│
├── docs/
│   └── promql_queries.md            # All useful PromQL queries with descriptions
│
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions CI/CD pipeline
│
├── dvc.yaml                         # 5-stage DVC pipeline definition
├── conftest.py                      # Pytest root config (fixes src import)
├── setup.py                         # pip install -e . (makes src importable)
├── requirements.txt
└── docker-compose.yml
```

---

## 3. Environment Setup

### Prerequisites

- Python 3.11 (cluster: `mlops_py311` conda environment)
- All packages already installed on the cluster — no additional `pip install` needed
- Git

### One-time install (makes `src` importable without `PYTHONPATH`)

```bash
cd ~/Stock-Price-Prediction-Project
pip install -e .
```

> **Why?** Without this, pytest and scripts outside the project root cannot find the `src` package. The `conftest.py` file handles this automatically for pytest, but `pip install -e .` covers all other cases.

### Make all scripts executable

```bash
chmod +x scripts/*.sh
```

---

## 4. Configuration

**All parameters live in one file: `configs/config.yaml`**  
No hardcoded values exist anywhere in the codebase.

```yaml
data:
  ticker: "AAPL"            # change to any Yahoo Finance symbol
  start_date: "2018-01-01"
  end_date:   "2024-12-31"
  train_split: 0.70
  val_split:   0.15

model:
  params:
    n_estimators: 100
    max_depth:    10

monitoring:
  drift_threshold:            0.1   # KS p-value threshold
  alert_error_rate_threshold: 0.05  # 5% error rate triggers alert
```

To change the stock ticker, edit `configs/config.yaml` and re-run the data pipeline. DVC will detect the parameter change and re-run only the affected stages.

---

## 5. Part A — Data Ingestion & Validation

### What it does

1. Downloads OHLCV data from Yahoo Finance → `data/raw/`
2. Validates against `src/data/schema.yaml` (missing values, bounds, High ≥ Low)
3. Writes `artifacts/data_validation_report.json`

### Run

```bash
# Full data pipeline (ingest + validate + clean + features)
./scripts/run_data_pipeline.sh

# Or step by step:
python -m src.data.ingest
python -m src.data.validate --input data/raw/AAPL_raw_*.csv

# With DVC (skips unchanged stages automatically):
dvc repro
```

### Key outputs

| Path | Description |
|---|---|
| `data/raw/AAPL_raw_YYYYMMDD.csv` | Raw OHLCV data |
| `artifacts/data_validation_report.json` | Pass/fail report with per-column stats |

---

## 6. Part B — Feature Engineering

### What it does

1. Cleans raw data → `data/interim/`
2. Computes 22 features: log returns, SMA (5, 20), RSI, MACD, Bollinger Bands, ATR, volatility, volume ratio, lag features
3. Builds binary target: 1 if next-day close > today's close
4. Saves drift baseline statistics → `artifacts/drift_baseline/stats.json`

### Run

```bash
# Runs automatically as part of the data pipeline
./scripts/run_data_pipeline.sh

# Or directly:
python -m src.features.build_features --input data/interim/AAPL_*_clean.csv
```

### Key outputs

| Path | Description |
|---|---|
| `data/interim/AAPL_*_clean.csv` | Cleaned OHLCV data |
| `data/processed/AAPL_features_*.csv` | 22-feature matrix + target column |
| `artifacts/drift_baseline/stats.json` | Mean, std, percentiles per feature (used by drift detection) |

---

## 7. Part C — Model Training & MLflow

### What it does

1. Loads processed features, splits chronologically (70% train / 15% val / 15% test)
2. Trains RandomForestClassifier with hyperparameters from `config.yaml`
3. Logs everything to MLflow: params, metrics (F1, ROC-AUC, accuracy, precision, recall), confusion matrices, feature importances, model artifact, git commit hash
4. Applies evaluation gate — fails if val F1 < threshold
5. Promotes model to **Staging** (or **Production** with `--auto-promote`)

### Run

```bash
# Train + evaluate + promote to Staging
./scripts/run_training.sh

# Train + promote straight to Production
./scripts/run_training.sh --auto-promote

# With a custom F1 gate
./scripts/run_training.sh --min-f1 0.55 --auto-promote

# View all experiments in the MLflow UI
mlflow ui --port 5001
# Open: http://localhost:5001
```

### Key outputs

| Path | Description |
|---|---|
| `mlruns/` | MLflow tracking store (all runs, metrics, artifacts) |
| `artifacts/metrics/confusion_matrix_val.json` | Validation confusion matrix |
| `artifacts/metrics/feature_importances.csv` | Feature importance ranking |
| `artifacts/retrain_history.json` | Log of all retraining events |

### MLflow registry operations

```bash
# List all registered model versions
python -m src.models.registry --list

# Promote a specific run to Production
python -m src.models.registry --promote --run-id <run_id> --stage Production

# Emergency rollback (archive Production, promote Staging)
python -m src.models.registry --rollback
```

---

## 8. Part D — FastAPI Serving

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — always returns 200 if process is alive |
| `GET` | `/ready` | Readiness probe — returns 200 only when model is loaded |
| `POST` | `/predict` | Run inference on a single feature vector |
| `GET` | `/docs` | Interactive Swagger UI |

### Run

```bash
# Start API (must have a Production model in MLflow first)
uvicorn src.api.main:app --host 0.0.0.0 --port 8002 --reload
```

### Test the API

```bash
# Health check
curl http://localhost:8002/health

# Readiness check
curl http://localhost:8002/ready

# Prediction request
curl -X POST http://localhost:8002/predict \
  -H "Content-Type: application/json" \
  -d '{
    "log_return": 0.012, "pct_return": 0.012,
    "sma_5": 182.5, "close_to_sma_5": 0.005,
    "sma_20": 180.0, "close_to_sma_20": 0.014,
    "rsi": 58.3,
    "macd_line": 1.2, "macd_signal": 0.9, "macd_hist": 0.3,
    "bb_upper": 190.0, "bb_mid": 180.0, "bb_lower": 170.0, "bb_width": 0.111,
    "atr": 3.4, "volatility": 0.21,
    "volume_sma_5": 55000000.0, "volume_ratio": 1.1,
    "log_return_lag1": 0.008, "log_return_lag2": -0.003,
    "log_return_lag3": 0.011, "log_return_lag5": 0.005
  }'

# Expected response:
# {"prediction":0,"label":"DOWN","probability_up":0.27,"probability_down":0.73,
#  "model_version":"Production","predicted_at":"2026-04-25T09:01:51Z"}

# View interactive docs
# Open: http://localhost:8002/docs
```

### How prediction logging works

Every POST `/predict` request appends one record to `data/predictions/prediction_log.jsonl`:

```json
{
  "timestamp": "2026-04-25T09:01:51Z",
  "features": { "log_return": 0.012, ... },
  "prediction": 0,
  "probability_up": 0.27,
  "probability_down": 0.73,
  "model_version": "Production",
  "ground_truth": null
}
```

The `ground_truth` field is `null` until the actual outcome is known. When you add it, the accuracy and error-rate metrics update automatically.

---

## 9. Part E — Monitoring, Drift & Retraining

### Drift Detection

Compares the current feature distribution (from the prediction log) against the baseline statistics saved during feature engineering, using a two-sample KS-test.

```bash
# Run drift detection manually
python -m src.monitoring.drift

# Output example:
# [drift] DRIFT DETECTED | 22/22 features drifted
# report → artifacts/drift_report.json
```

### Alert Evaluation

```bash
# Check all alert rules (error rate, drift, low accuracy)
python -m src.monitoring.alerting

# Output example:
# [CRITICAL] HighErrorRate: Error rate 36.00% exceeds threshold 5%
# [WARNING]  DataDriftDetected: Data drift detected in 22 features
```

### Retraining Pipeline

```bash
# Check triggers only — no retraining (dry run)
python -m src.pipelines.retrain_pipeline --dry-run

# Retrain if drift or accuracy drop detected
./scripts/run_retrain.sh

# Force retrain unconditionally
./scripts/run_retrain.sh --force

# Retrain without re-fetching data (faster)
./scripts/run_retrain.sh --force --skip-data-pipeline
```

### Simulate prediction data (for testing monitoring)

```bash
# Generate 200 normal predictions
python scripts/simulate_predictions.py --n 200 --mode normal --label

# Generate 300 drifted predictions (triggers drift alerts)
python scripts/simulate_predictions.py --n 300 --mode drift --label

# Verify the log
wc -l data/predictions/prediction_log.jsonl
```

---

## 10. Running Prometheus & Grafana

> These run as **local binaries** — no Docker required.  
> Ports 9090 and 3000 are already in use on this cluster, so we use 9091 and 3001.

### Step 1 — Start the metrics exporter (Terminal 1)

```bash
cd ~/Stock-Price-Prediction-Project
python -m src.monitoring.metrics --port 8001
```

Verify: `curl http://localhost:8001/metrics | grep prediction_log_size`

### Step 2 — Start Prometheus (Terminal 2)

```bash
cd ~/Stock-Price-Prediction-Project

# First run: downloads ~80 MB binary automatically
./scripts/start_prometheus_local.sh --port 9091 --metrics-port 8001
```

Verify:
- Targets: http://localhost:9091/targets → `stock-monitoring` must show **UP**
- Alerts: http://localhost:9091/alerts → shows 5 alert rules

### Step 3 — Start Grafana (Terminal 3)

```bash
cd ~/Stock-Price-Prediction-Project

# First run: downloads ~120 MB binary automatically
./scripts/install_grafana.sh --port 3001 --prometheus-port 9091
```

Open: http://localhost:3001 → Login: **admin / admin**

### Step 4 — Add Prometheus datasource in Grafana

1. Go to **☰ → Connections → Data sources**
2. Click **Add data source → Prometheus**
3. Set URL: `http://localhost:9091`
4. Click **Save & test** → should show ✅

### Step 5 — Build dashboard panels

Go to **☰ → Dashboards → New → New dashboard → Add visualization**

| Panel | Type | Query |
|---|---|---|
| Total Predictions | Stat | `prediction_log_size` |
| Features Drifting | Stat | `sum(data_drift_detected)` |
| Model Accuracy | Gauge | `model_real_accuracy` |
| Error Rate | Stat | `1 - model_real_accuracy` |
| UP vs DOWN / min | Time series | `increase(prediction_up_total[1m])` |
| KS Stat per feature | Time series | `drift_ks_statistic` |
| Drift table | Table | `drift_ks_statistic` (instant query) |
| Confidence bands | Time series | `histogram_quantile(0.50, rate(prediction_probability_up_bucket[5m]))` |

> See `docs/promql_queries.md` for the full list of PromQL queries.

---

## 11. Full Stack — Running Everything Together

Open **5 terminals** simultaneously:

```
Terminal 1 │ Metrics exporter
Terminal 2 │ Prometheus
Terminal 3 │ Grafana
Terminal 4 │ FastAPI
Terminal 5 │ Your work (pipelines, tests, etc.)
```

### Terminal 1 — Metrics exporter

```bash
cd ~/Stock-Price-Prediction-Project
python -m src.monitoring.metrics --port 8001
```

### Terminal 2 — Prometheus

```bash
cd ~/Stock-Price-Prediction-Project
./scripts/start_prometheus_local.sh --port 9091 --metrics-port 8001
```

### Terminal 3 — Grafana

```bash
cd ~/Stock-Price-Prediction-Project
./scripts/install_grafana.sh --port 3001 --prometheus-port 9091
```

### Terminal 4 — FastAPI

```bash
cd ~/Stock-Price-Prediction-Project
uvicorn src.api.main:app --host 0.0.0.0 --port 8002 --reload
```

### Terminal 5 — Send traffic and watch dashboards update

```bash
cd ~/Stock-Price-Prediction-Project

# Populate log with drifted data
python scripts/simulate_predictions.py --n 300 --mode drift --label

# Or send real predictions to the API
curl -X POST http://localhost:8002/predict \
  -H "Content-Type: application/json" \
  -d '{"log_return":0.012,"pct_return":0.012,"sma_5":182.5,...}'

# Keep sending traffic every 30 seconds
watch -n 30 "python scripts/simulate_predictions.py --n 10 --mode drift"
```

### Data flow

```
curl /predict
    │
    ▼
FastAPI (8002)
    │  writes one record per request
    ▼
data/predictions/prediction_log.jsonl
    │
    ▼  every 15 seconds
Metrics Exporter (8001)
    │  exposes /metrics
    ▼  scrapes every 15 seconds
Prometheus (9091)
    │  stores time-series data
    ▼  reads every 30 seconds
Grafana (3001)
    │
    ▼
Dashboard panels update automatically
```

---

## 12. Docker Setup

Docker provides full environment parity across machines. All four services are defined in `docker-compose.yml`.

### Port mapping (avoids cluster conflicts)

| Service | Host Port | Container Port | URL |
|---|---|---|---|
| api | **8002** | 8002 | http://localhost:8002 |
| monitoring | **8001** | 8001 | http://localhost:8001/metrics |
| prometheus | **9091** | 9090 | http://localhost:9091 |
| grafana | **3001** | 3000 | http://localhost:3001 |

### Prerequisites

```bash
# Check Docker is available
docker --version
docker-compose --version
```

### Build and start all services

```bash
cd ~/Stock-Price-Prediction-Project

# Build images and start all 4 containers
docker-compose up --build

# Start in background
docker-compose up --build -d

# View logs
docker-compose logs -f api
docker-compose logs -f monitoring
```

### Start individual services

```bash
# API only (when model already trained locally)
docker-compose up api

# Monitoring stack only
docker-compose up monitoring prometheus grafana
```

### Build images individually

```bash
# API image
docker build -f docker/api.Dockerfile -t stock-api .

# Training image
docker build -f docker/training.Dockerfile -t stock-training .

# Monitoring image
docker build -f docker/monitoring.Dockerfile -t stock-monitoring .
```

### Run training inside Docker

```bash
docker run \
  -v $(pwd)/mlruns:/app/mlruns \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/artifacts:/app/artifacts \
  stock-training
```

### Stop everything

```bash
docker-compose down

# Remove volumes too (wipes Prometheus + Grafana data)
docker-compose down -v
```

### Important: two prometheus.yml files

| File | Used by | Hostnames |
|---|---|---|
| `docker/prometheus.yml` | Prometheus **container** | `monitoring:8001` (Docker network) |
| `.prometheus/prometheus_local.yml` | Local binary | `localhost:8001` |

These are auto-generated correctly — do not mix them up.

### Grafana datasource file

`docker/grafana/provisioning/datasources/prometheus.yml` is a **Grafana** config file (not a Prometheus config), despite the name. It tells Grafana where Prometheus lives:

```yaml
# yaml-language-server: $schema=false
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    url: http://localhost:9091   # local runs
    # url: http://prometheus:9090  # Docker runs (use container name)
```

The VS Code warning `Property apiVersion is not allowed` is a false alarm — the file is correct.

---

## 13. CI/CD — GitHub Actions

The pipeline is defined in `.github/workflows/ci.yml` and runs automatically on every push to `main`.

### Pipeline stages

```
Push to main
    │
    ├─► lint          (ruff — code quality)
    │       │
    │       ▼
    ├─► test          (pytest — all 63 unit tests)
    │       │
    │       ▼ (main branch only)
    ├─► data-pipeline (ingest → validate → features)
    │       │
    │       ▼
    ├─► train         (train → evaluate → promote to Staging)
    │       │
    │       ▼
    └─► docker-build  (build API image + test /health endpoint)

    (weekly schedule only)
    └─► drift-check   (dry-run trigger evaluation)
```

### Triggers

| Event | Jobs that run |
|---|---|
| Push to `main` | All 6 jobs |
| Pull request to `main` | lint + test only |
| Weekly schedule (Sunday midnight) | lint + test + drift-check |
| Manual trigger (workflow_dispatch) | All jobs + optional force_retrain |

### Manual trigger

Go to **GitHub → Actions → MLOps CI/CD Pipeline → Run workflow**  
Set `force_retrain = true` to retrain unconditionally.

---

## 14. Running Tests

```bash
cd ~/Stock-Price-Prediction-Project

# All 63 tests
pytest tests/ -v

# Individual test files
pytest tests/test_data.py     -v   # 12 tests — data ingestion & validation
pytest tests/test_features.py -v   # 16 tests — technical indicators & baseline
pytest tests/test_model.py    -v   # 17 tests — train/evaluate/predict/registry
pytest tests/test_api.py      -v   # 18 tests — all API endpoints

# Quick pass/fail (no verbose output)
pytest tests/ -q
```

> **No `PYTHONPATH=.` needed** — `conftest.py` in the project root handles this automatically.

---

## 15. Port Reference

| Service | Port | How to check |
|---|---|---|
| FastAPI | **8002** | `curl http://localhost:8002/health` |
| Metrics exporter | **8001** | `curl http://localhost:8001/metrics` |
| Prometheus | **9091** | http://localhost:9091/targets |
| Grafana | **3001** | http://localhost:3001 (admin/admin) |
| MLflow UI | **5001** | `mlflow ui --port 5001` |

### Check which ports are free

```bash
for port in 8001 8002 9091 3001 5001; do
    (echo >/dev/tcp/localhost/$port) 2>/dev/null \
        && echo "  $port → IN USE" \
        || echo "  $port → FREE"
done
```

### Change ports

All scripts accept `--port` flags:

```bash
# Custom ports
python -m src.monitoring.metrics --port 8003
./scripts/start_prometheus_local.sh --port 9093 --metrics-port 8003
./scripts/install_grafana.sh --port 3002 --prometheus-port 9093
uvicorn src.api.main:app --port 8005
```

---

## 16. Troubleshooting

### `ModuleNotFoundError: No module named 'src'`

```bash
# Fix: install the package in editable mode
pip install -e .
# conftest.py also handles this automatically for pytest
```

### Port already in use

```bash
# Find what's using a port
lsof -i :9090

# Pick a free port — check availability
for port in 9091 9092 9093; do
    (echo >/dev/tcp/localhost/$port) 2>/dev/null \
        && echo "$port IN USE" || echo "$port FREE"
done
```

### Grafana downloads but exits immediately

```bash
# Clean up and reinstall with the debug script
rm -rf .grafana
rm -f /tmp/grafana-*.tar.gz
./scripts/install_grafana.sh --port 3001 --prometheus-port 9091
# Script prints each of 7 steps so you can see exactly where it fails
```

### Drift detection shows 0 features

The prediction log needs at least 30 records. Populate it first:

```bash
python scripts/simulate_predictions.py --n 300 --mode drift --label
python -m src.monitoring.drift
```

### Prometheus shows target as DOWN

The metrics exporter must be running before Prometheus scrapes it:

```bash
# Terminal 1 first:
python -m src.monitoring.metrics --port 8001

# Then Terminal 2:
./scripts/start_prometheus_local.sh --port 9091 --metrics-port 8001
```

### API returns 503 on /predict

The model is not loaded. Make sure a Production model exists in MLflow:

```bash
# Check registered models
python -m src.models.registry --list

# If none, train and promote first
./scripts/run_training.sh --auto-promote
```

### MLflow model not found at startup

```bash
# Check what stage the model is in
python -m src.models.registry --list

# Promote to Production if it's in Staging
python -m src.models.registry --promote --run-id <run_id> --stage Production
```

### VS Code warning on `datasources/prometheus.yml`

The warning `Property apiVersion is not allowed` is from VS Code's YAML schema validator misidentifying the file as a Prometheus config. The file content is correct for Grafana. Add this to the top to silence the warning:

```yaml
# yaml-language-server: $schema=false
```

---

## Quick Reference — Most Common Commands

```bash
# ── Full pipeline from scratch ────────────────────────────────────────────────
./scripts/run_data_pipeline.sh          # ingest → validate → features
./scripts/run_training.sh --auto-promote  # train → evaluate → Production

# ── Start all services ────────────────────────────────────────────────────────
python -m src.monitoring.metrics --port 8001                          # T1
./scripts/start_prometheus_local.sh --port 9091 --metrics-port 8001  # T2
./scripts/install_grafana.sh --port 3001 --prometheus-port 9091       # T3
uvicorn src.api.main:app --host 0.0.0.0 --port 8002 --reload          # T4

# ── Send test traffic ─────────────────────────────────────────────────────────
python scripts/simulate_predictions.py --n 300 --mode drift --label

# ── Check monitoring ──────────────────────────────────────────────────────────
python -m src.monitoring.drift
python -m src.monitoring.alerting

# ── Retrain if needed ─────────────────────────────────────────────────────────
./scripts/run_retrain.sh

# ── Run tests ─────────────────────────────────────────────────────────────────
pytest tests/ -v

# ── DVC pipeline ──────────────────────────────────────────────────────────────
dvc repro                               # runs only changed stages

# ── Docker ───────────────────────────────────────────────────────────────────
docker-compose up --build
docker-compose down
```