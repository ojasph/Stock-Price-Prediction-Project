# Stock Price Prediction — MLOps Project

> End-to-end MLOps pipeline for predicting next-day stock price direction (UP / DOWN)  
> using a RandomForest classifier trained on historical OHLCV data.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Directory Structure](#3-directory-structure)
4. [Prerequisites & Installation](#4-prerequisites--installation)
5. [Configuration](#5-configuration)
6. [Running the Full Pipeline](#6-running-the-full-pipeline)
7. [Part A — Data Ingestion & Validation](#7-part-a--data-ingestion--validation)
8. [Part B — Feature Engineering](#8-part-b--feature-engineering)
9. [Part C — Model Training & MLflow](#9-part-c--model-training--mlflow)
10. [Part D — FastAPI Serving](#10-part-d--fastapi-serving)
11. [Part E — Monitoring, Drift & Retraining](#11-part-e--monitoring-drift--retraining)
12. [Prometheus & Grafana (Local)](#12-prometheus--grafana-local)
13. [Docker Deployment](#13-docker-deployment)
14. [CI/CD — GitHub Actions](#14-cicd--github-actions)
15. [Running Tests](#15-running-tests)
16. [Port Reference & Troubleshooting](#16-port-reference--troubleshooting)

---

## 1. Project Overview

| Item | Detail |
|---|---|
| **Task** | Binary classification: will next-day close > today's close? |
| **Model** | RandomForestClassifier (scikit-learn) |
| **ML metrics** | F1-score, ROC-AUC |
| **Business metric** | Inference latency < 200 ms |
| **Data source** | Yahoo Finance via `yfinance` |
| **Experiment tracking** | MLflow (SQLite backend) |
| **Data versioning** | DVC |
| **API** | FastAPI |
| **Monitoring** | Prometheus + Grafana |
| **Containerisation** | Docker + Docker Compose |
| **CI/CD** | GitHub Actions |

---

## 2. Architecture

```
                        ┌─────────────────────────────┐
                        │       configs/config.yaml    │
                        │  (single source of truth)    │
                        └──────────────┬──────────────┘
                                       │ read by every module
         ┌─────────────────────────────▼──────────────────────────────┐
         │                    Data Pipeline                            │
         │  Yahoo Finance → ingest → validate → clean → features      │
         │                    (DVC tracked, reproducible)             │
         └─────────────────────────────┬──────────────────────────────┘
                                       │
         ┌─────────────────────────────▼──────────────────────────────┐
         │                  Training Pipeline                          │
         │  train → evaluate (F1 gate) → MLflow registry → promote   │
         └─────────────────────────────┬──────────────────────────────┘
                                       │
         ┌─────────────────────────────▼──────────────────────────────┐
         │               FastAPI  (port 8000)                         │
         │   GET /health   GET /ready   POST /predict                 │
         │   logs every request → data/predictions/prediction_log.jsonl│
         └────────────────┬────────────────────────────────────────────┘
                          │
         ┌────────────────▼──────────────────────────────────────────┐
         │          Monitoring Stack                                  │
         │  metrics exporter (8001) → Prometheus (9090) → Grafana (3000)│
         │  drift detection · alerting · automated retraining         │
         └───────────────────────────────────────────────────────────┘
```

---

## 3. Directory Structure

```
Stock-Price-Prediction-Project/
│
├── configs/
│   └── config.yaml                   # ALL parameters live here — nothing is hardcoded
│
├── data/
│   ├── raw/                          # Downloaded OHLCV CSVs          (DVC tracked)
│   ├── interim/                      # Cleaned data
│   ├── processed/                    # Feature matrix, model input
│   └── predictions/
│       └── prediction_log.jsonl      # One JSON record per API request
│
├── src/
│   ├── data/
│   │   ├── ingest.py                 # Downloads from Yahoo Finance
│   │   ├── validate.py               # Schema + quality checks → validation report
│   │   └── schema.yaml               # Column types, bounds, constraints
│   │
│   ├── features/
│   │   ├── indicators.py             # Pure functions: RSI, MACD, ATR, Bollinger, etc.
│   │   └── build_features.py         # Assembles feature matrix + saves drift baseline
│   │
│   ├── models/
│   │   ├── train.py                  # Train + log everything to MLflow
│   │   ├── evaluate.py               # Evaluate + F1 gate for CI/CD
│   │   ├── predict.py                # Single-row and batch inference
│   │   └── registry.py               # MLflow Model Registry (aliases, rollback)
│   │
│   ├── pipelines/
│   │   ├── data_pipeline.py          # ingest → validate → clean → features
│   │   ├── training_pipeline.py      # train → evaluate → promote
│   │   └── retrain_pipeline.py       # Triggered by drift or accuracy drop
│   │
│   ├── monitoring/
│   │   ├── metrics.py                # Prometheus exporter — reads log, runs drift
│   │   ├── drift.py                  # KS-test drift detection vs baseline
│   │   └── alerting.py               # Python-side alert evaluator (no Prometheus needed)
│   │
│   ├── api/
│   │   ├── main.py                   # FastAPI app + lifespan model loading
│   │   ├── routes.py                 # /health  /ready  /predict
│   │   ├── schemas.py                # Pydantic request/response models (22 features)
│   │   └── utils.py                  # PredictionLogger, model URI helper
│   │
│   └── utils/
│       ├── logger.py                 # Centralised logger used by every module
│       └── config_loader.py          # Loads configs/config.yaml
│
├── tests/
│   ├── test_data.py                  # 12 tests — ingestion & validation
│   ├── test_features.py              # 16 tests — indicators & drift baseline
│   ├── test_model.py                 # 17 tests — train / evaluate / predict / registry
│   └── test_api.py                   # 18 tests — /health, /ready, /predict
│
├── docker/
│   ├── api.Dockerfile                # FastAPI service image
│   ├── training.Dockerfile           # Isolated training image
│   ├── monitoring.Dockerfile         # Metrics exporter image
│   ├── prometheus.yml                # Prometheus scrape config (Docker hostnames)
│   ├── alert_rules.yml               # 5 Prometheus alert rules
│   └── grafana/
│       └── provisioning/
│           ├── datasources/
│           │   └── prometheus.yml    # Grafana datasource → Prometheus
│           └── dashboards/
│               ├── dashboard.yml     # Dashboard provider config
│               └── stock_prediction.json  # 10-panel auto-provisioned dashboard
│
├── scripts/
│   ├── run_data_pipeline.sh          # One command: full data pipeline
│   ├── run_training.sh               # One command: train + promote
│   ├── run_retrain.sh                # Trigger-based retraining
│   ├── simulate_predictions.py       # Populate prediction log for testing
│   ├── start_prometheus_local.sh     # Download + run Prometheus binary (no Docker)
│   └── install_grafana.sh            # Download + run Grafana binary (no Docker)
│
├── artifacts/
│   ├── drift_baseline/stats.json     # Feature stats from training split (used by drift)
│   ├── metrics/                      # Confusion matrices, feature importances
│   ├── retrain_history.json          # Log of every retraining event
│   └── logs/                         # Per-module log files
│
├── docs/
│   └── promql_queries.md             # All useful PromQL queries with descriptions
│
├── .github/workflows/
│   └── ci.yml                        # GitHub Actions CI/CD pipeline
│
├── dvc.yaml                          # 5-stage DVC pipeline definition
├── mlflow.db                         # MLflow SQLite backend (created on first train)
├── mlruns/                           # MLflow artifact store
├── conftest.py                       # Pytest: adds project root to sys.path
├── setup.py                          # pip install -e . (makes src importable)
├── requirements.txt
└── docker-compose.yml
```

---

## 4. Prerequisites & Installation

### Requirements

- Python 3.11+
- Git
- Docker & Docker Compose *(optional — only needed for the Docker workflow)*

### Install

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Stock-Price-Prediction-Project.git
cd Stock-Price-Prediction-Project

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install the project package
#    This makes `from src.xxx import yyy` work everywhere —
#    in scripts, tests, notebooks, and Docker — without PYTHONPATH.
pip install -e .

# 5. Make scripts executable
chmod +x scripts/*.sh
```

### Verify

```bash
python -c "from src.utils.config_loader import load_config; print('OK')"
pytest tests/ -q
```

---

## 5. Configuration

**`configs/config.yaml` is the single source of truth. No values are hardcoded anywhere in the codebase.**

```yaml
data:
  ticker:     "AAPL"        # any Yahoo Finance symbol, e.g. "MSFT", "TSLA"
  start_date: "2018-01-01"
  end_date:   "2024-12-31"
  train_split: 0.70         # 70% train / 15% val / 15% test (chronological)
  val_split:   0.15

model:
  params:
    n_estimators: 100       # RandomForest hyperparameters
    max_depth:    10

mlflow:
  tracking_uri: "sqlite:///mlflow.db"   # SQLite backend (portable, works in Docker)
  artifact_root: "./mlruns"             # artifacts stored relative to project root
  experiment_name: "stock-price-prediction"

api:
  model_version: "Production"   # MLflow alias to load at startup

monitoring:
  drift_threshold:            0.1    # KS p-value below this = drift detected
  alert_error_rate_threshold: 0.05   # error rate above 5% triggers alert
```

To switch stocks, change `ticker` and `start_date`/`end_date`, then re-run the data pipeline. DVC detects changed parameters and only re-runs affected stages.

> **Why SQLite?** MLflow's default filesystem backend records artifact paths as absolute host paths. This breaks inside Docker containers where the host path does not exist. The SQLite backend stores everything relative to the project root, so `./mlruns` resolves correctly both on the host and inside any container.

---

## 6. Running the Full Pipeline

This is the complete sequence from a fresh clone to a running API with monitoring.

```bash
# Step 1 — Data: ingest, validate, clean, feature engineering
./scripts/run_data_pipeline.sh

# Step 2 — Model: train, evaluate, promote to Production
./scripts/run_training.sh --auto-promote

# Step 3 — API: serve predictions
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Step 4 — Populate monitoring data (separate terminal)
python scripts/simulate_predictions.py --n 300 --mode drift --label

# Step 5 — Monitoring stack (three terminals, see Section 12)
python -m src.monitoring.metrics --port 8001
./scripts/start_prometheus_local.sh --port 9090 --metrics-port 8001
./scripts/install_grafana.sh --port 3000 --prometheus-port 9090
```

Or use Docker to run everything in one command (see [Section 13](#13-docker-deployment)).

---

## 7. Part A — Data Ingestion & Validation

### What happens

1. `ingest.py` — downloads OHLCV data from Yahoo Finance → `data/raw/AAPL_raw_YYYYMMDD.csv`
2. `validate.py` — runs 5 checks against `schema.yaml`:
   - All required columns present
   - Missing values below 2% per column
   - All prices ≥ 0
   - High ≥ Low for every row
   - Minimum 100 rows
3. Writes `artifacts/data_validation_report.json` — fails the pipeline on any violation

### Commands

```bash
# Recommended: full pipeline in one command
./scripts/run_data_pipeline.sh

# Step by step
python -m src.data.ingest
python -m src.data.validate --input data/raw/AAPL_raw_*.csv

# Via DVC (skips unchanged stages)
dvc repro
```

### Outputs

| Path | Description |
|---|---|
| `data/raw/AAPL_raw_YYYYMMDD.csv` | Raw OHLCV data |
| `artifacts/data_validation_report.json` | Pass/fail with per-column stats |

---

## 8. Part B — Feature Engineering

### What happens

1. Forward-fills isolated missing values, drops remaining NaNs → `data/interim/`
2. Computes **22 features** from OHLCV data:
   - Log return, percentage return
   - SMA (5, 20), distance from SMA
   - RSI (14), MACD (line, signal, histogram)
   - Bollinger Bands (upper, mid, lower, width)
   - ATR, rolling volatility (10-day annualised)
   - Volume SMA (5), volume ratio
   - Lag features: log_return at t-1, t-2, t-3, t-5
3. Builds binary **target**: 1 if next-day close > today's close, else 0
4. Saves **drift baseline statistics** (computed on training split only to avoid leakage) → `artifacts/drift_baseline/stats.json`

### Commands

```bash
# Runs automatically inside run_data_pipeline.sh
# Or directly:
python -m src.features.build_features --input data/interim/AAPL_*_clean.csv
```

### Outputs

| Path | Description |
|---|---|
| `data/interim/AAPL_*_clean.csv` | Cleaned OHLCV |
| `data/processed/AAPL_features_*.csv` | 22 features + target column |
| `artifacts/drift_baseline/stats.json` | Mean, std, percentiles, skew per feature |

---

## 9. Part C — Model Training & MLflow

### What happens

1. Chronological split — 70% train / 15% val / 15% test (no shuffling — time-series data)
2. Trains `RandomForestClassifier` with hyperparameters from `config.yaml`
3. Logs to MLflow: all hyperparameters, train/val/test metrics (F1, ROC-AUC, accuracy, precision, recall), confusion matrices as JSON, feature importances as CSV, fitted model artifact, git commit hash
4. **Evaluation gate** — fails the pipeline if val F1 < `--min-f1` (default 0.50)
5. Promotes to **Staging**, then optionally to **Production** via model alias

### Commands

```bash
# Train + evaluate + promote to Staging
./scripts/run_training.sh

# Train + promote directly to Production
./scripts/run_training.sh --auto-promote

# With stricter F1 gate
./scripts/run_training.sh --min-f1 0.55 --auto-promote

# View all experiments
mlflow ui --port 5000
# Open: http://localhost:5000
```

### Registry operations

```bash
# List all registered versions
python -m src.models.registry --list

# Promote a run to Production
python -m src.models.registry --promote --run-id <run_id> --stage Production

# Emergency rollback — remove @production alias, set it on previous version
python -m src.models.registry --rollback
```

### Outputs

| Path | Description |
|---|---|
| `mlflow.db` | MLflow SQLite registry |
| `mlruns/` | Artifact store (models, metrics, plots) |
| `artifacts/metrics/confusion_matrix_val.json` | Validation confusion matrix |
| `artifacts/metrics/feature_importances.csv` | Ranked feature importances |
| `artifacts/metrics/eval_report_test.json` | Full test-set evaluation |

---

## 10. Part D — FastAPI Serving

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness — always 200 if process is alive |
| `GET` | `/ready` | Readiness — 200 only when model is loaded |
| `POST` | `/predict` | Inference on a single 22-feature vector |
| `GET` | `/docs` | Interactive Swagger UI |

### Start the API

```bash
# Requires a Production model in MLflow (run training first)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Test the API

```bash
# Liveness
curl http://localhost:8000/health
# → {"status":"ok","version":"1.0.0"}

# Readiness
curl http://localhost:8000/ready
# → {"status":"ready","model_loaded":true,"model_uri":"models:/stock-price-prediction@production"}

# Prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "log_return": 0.012,      "pct_return": 0.012,
    "sma_5": 182.5,           "close_to_sma_5": 0.005,
    "sma_20": 180.0,          "close_to_sma_20": 0.014,
    "rsi": 58.3,
    "macd_line": 1.2,         "macd_signal": 0.9,       "macd_hist": 0.3,
    "bb_upper": 190.0,        "bb_mid": 180.0,           "bb_lower": 170.0,
    "bb_width": 0.111,
    "atr": 3.4,               "volatility": 0.21,
    "volume_sma_5": 55000000, "volume_ratio": 1.1,
    "log_return_lag1": 0.008, "log_return_lag2": -0.003,
    "log_return_lag3": 0.011, "log_return_lag5": 0.005
  }'
# → {"prediction":0,"label":"DOWN","probability_up":0.27,
#    "probability_down":0.73,"model_version":"Production",
#    "predicted_at":"2026-04-25T09:01:51Z"}
```

Open **http://localhost:8000/docs** for the full interactive API reference.

### Prediction logging

Every `POST /predict` appends one record to `data/predictions/prediction_log.jsonl`:

```json
{
  "timestamp":       "2026-04-25T09:01:51Z",
  "features":        { "log_return": 0.012, "rsi": 58.3, "..." : "..." },
  "prediction":      0,
  "probability_up":  0.27,
  "probability_down": 0.73,
  "model_version":   "Production",
  "ground_truth":    null
}
```

Set `ground_truth` to the actual next-day outcome to enable real-world accuracy tracking in Grafana.

---

## 11. Part E — Monitoring, Drift & Retraining

### Drift detection

Runs a two-sample Kolmogorov-Smirnov test comparing the current feature distribution (from the prediction log) against the training baseline.

```bash
python -m src.monitoring.drift
# [drift] DRIFT DETECTED | 5/22 features drifted
# report → artifacts/drift_report.json
```

### Alert evaluation

```bash
python -m src.monitoring.alerting
# [CRITICAL] HighErrorRate: Error rate 36.00% exceeds threshold 5%
# [WARNING]  DataDriftDetected: Data drift detected in 5 features
```

Three rules are evaluated:

| Alert | Condition | Severity |
|---|---|---|
| `HighErrorRate` | ground-truth error rate > 5% | critical |
| `DataDriftDetected` | any feature KS p-value < threshold | warning |
| `LowModelAccuracy` | real-world accuracy < 50% | critical |

### Retraining pipeline

```bash
# Check triggers only — safe to run anytime, no side effects
python -m src.pipelines.retrain_pipeline --dry-run

# Retrain if drift or accuracy drop detected
./scripts/run_retrain.sh

# Unconditional retrain
./scripts/run_retrain.sh --force

# Retrain without re-ingesting data (faster iteration)
./scripts/run_retrain.sh --force --skip-data-pipeline
```

Every retraining event is appended to `artifacts/retrain_history.json`:

```json
{
  "retrained_at":    "2026-04-25T10:00:00",
  "trigger_reasons": ["drift: 5/22 features drifted"],
  "run_id":          "abc123...",
  "val_f1":          0.54,
  "promoted_to":     "Production"
}
```

### Simulate prediction data

For testing the monitoring stack without live traffic:

```bash
# 200 normal predictions (on-baseline, no drift)
python scripts/simulate_predictions.py --n 200 --mode normal --label

# 300 drifted predictions (triggers drift + error rate alerts)
python scripts/simulate_predictions.py --n 300 --mode drift --label

# Verify
wc -l data/predictions/prediction_log.jsonl
```

---

## 12. Prometheus & Grafana (Local)

These scripts download and run Prometheus and Grafana as local binaries — no Docker required. Binaries are downloaded once to `.prometheus/` and `.grafana/` and reused on subsequent runs.

### Open 4 terminals

**Terminal 1 — Metrics exporter**
```bash
# Reads prediction_log.jsonl every 15s, runs drift detection,
# exposes results as Prometheus metrics at /metrics
python -m src.monitoring.metrics --port 8001
```

Verify: `curl http://localhost:8001/metrics | grep prediction_log_size`

**Terminal 2 — Prometheus**
```bash
# First run: downloads ~80 MB binary automatically
./scripts/start_prometheus_local.sh --port 9090 --metrics-port 8001
```

Verify:
- http://localhost:9090/targets — `stock-monitoring` must show **UP**
- http://localhost:9090/alerts — shows all 5 alert rules

**Terminal 3 — Grafana**
```bash
# First run: downloads ~120 MB binary automatically
./scripts/install_grafana.sh --port 3000 --prometheus-port 9090
```

Open http://localhost:3000 → login **admin / admin**

**Terminal 4 — FastAPI (if not already running)**
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Add datasource in Grafana

1. **☰ → Connections → Data sources → Add data source → Prometheus**
2. URL: `http://localhost:9090`
3. **Save & test** → ✅ Successfully queried the Prometheus API

### Dashboard panels

Go to **☰ → Dashboards → New → New dashboard → Add visualization**

| Panel | Type | Query |
|---|---|---|
| Total Predictions | Stat | `prediction_log_size` |
| Features Drifting | Stat | `sum(data_drift_detected)` |
| Model Accuracy | Gauge | `model_real_accuracy` |
| Error Rate | Stat | `1 - model_real_accuracy` |
| UP vs DOWN / min | Time series | `increase(prediction_up_total[1m])` |
| KS Statistic per feature | Time series | `drift_ks_statistic` |
| Drift table | Table | `drift_ks_statistic` (instant) |
| Confidence p50 | Time series | `histogram_quantile(0.50, rate(prediction_probability_up_bucket[5m]))` |

See `docs/promql_queries.md` for the complete PromQL reference.

### Custom ports

If any default port is taken:

```bash
# Check which ports are free
for port in 8001 9090 3000; do
    (echo >/dev/tcp/localhost/$port) 2>/dev/null \
        && echo "$port → IN USE" || echo "$port → FREE"
done

# Then use consistent free ports across all three commands:
python -m src.monitoring.metrics --port 8003
./scripts/start_prometheus_local.sh --port 9092 --metrics-port 8003
./scripts/install_grafana.sh --port 3002 --prometheus-port 9092
```

---

## 13. Docker Deployment

Docker provides full environment parity — the application runs identically on any machine.

### Service map

| Service | Port | URL | Built from |
|---|---|---|---|
| `api` | 8000 | http://localhost:8000 | `docker/api.Dockerfile` |
| `monitoring` | 8001 | http://localhost:8001/metrics | `docker/monitoring.Dockerfile` |
| `prometheus` | 9090 | http://localhost:9090 | `prom/prometheus:v2.51.0` |
| `grafana` | 3000 | http://localhost:3000 | `grafana/grafana:10.4.0` |

### Prerequisites

```bash
docker --version          # 20.10+
docker-compose --version
```

### Before starting Docker — train the model locally first

Docker containers load the model from the shared `mlflow.db` and `mlruns/` volumes. These must exist before starting the stack:

```bash
# On the host (not inside Docker)
./scripts/run_data_pipeline.sh
./scripts/run_training.sh --auto-promote

# Verify a Production model exists
python -m src.models.registry --list
# Should show: v1 | Aliases: production
```

### Start everything

```bash
docker-compose up --build

# Background mode
docker-compose up --build -d

# View logs
docker-compose logs -f api
docker-compose logs -f monitoring
```

### Start individual services

```bash
docker-compose up api                          # API only
docker-compose up monitoring prometheus grafana  # monitoring stack only
```

### Build images individually

```bash
docker build -f docker/api.Dockerfile        -t stock-api .
docker build -f docker/training.Dockerfile   -t stock-training .
docker build -f docker/monitoring.Dockerfile -t stock-monitoring .
```

### Run training inside Docker

```bash
docker run \
  -v $(pwd)/mlruns:/app/mlruns \
  -v $(pwd)/mlflow.db:/app/mlflow.db \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/artifacts:/app/artifacts \
  stock-training
```

### Stop

```bash
docker-compose down          # stop containers, keep volumes
docker-compose down -v       # stop containers and delete volumes
```

### Key design decisions

**Two files named `prometheus.yml`:**

| File | Purpose | Hostname style |
|---|---|---|
| `docker/prometheus.yml` | Used by Prometheus container | `monitoring:8001` (Docker network) |
| `.prometheus/prometheus_local.yml` | Used by local binary (auto-generated) | `localhost:8001` |

**`docker/grafana/provisioning/datasources/prometheus.yml`** is a Grafana config file, not a Prometheus config — the shared name is coincidental. It tells Grafana where Prometheus lives. The VS Code warning `Property apiVersion is not allowed` is a false alarm from the YAML extension — add `# yaml-language-server: $schema=false` at the top to silence it.

**MLflow SQLite backend:** The `mlflow.db` file and `mlruns/` directory are both mounted as volumes so the running container can read the model that was registered on the host. This avoids the absolute-path issue that occurs with MLflow's default filesystem backend.

---

## 14. CI/CD — GitHub Actions

Defined in `.github/workflows/ci.yml`.

### Pipeline

```
Push to main / Pull Request
        │
        ├─► lint            ruff — code style
        │       │
        │       ▼
        ├─► test            pytest — all 63 unit tests
        │       │
        │       ▼  (main branch only)
        ├─► data-pipeline   ingest → validate → features
        │       │
        │       ▼
        ├─► train           train → F1 gate → promote to Staging
        │       │
        │       ▼
        └─► docker-build    build API image + smoke-test /health

(weekly, Sunday midnight UTC)
        └─► drift-check     dry-run trigger evaluation
```

### Trigger conditions

| Event | Jobs |
|---|---|
| Push to `main` | All 6 jobs |
| Pull request to `main` | `lint` + `test` only |
| Weekly schedule | `lint` + `test` + `drift-check` |
| `workflow_dispatch` (manual) | All jobs, optional `force_retrain` input |

### Manual trigger

Go to **GitHub → Actions → MLOps CI/CD Pipeline → Run workflow**

---

## 15. Running Tests

```bash
# All 63 tests
pytest tests/ -v

# By module
pytest tests/test_data.py     -v   # 12 tests — ingestion & validation
pytest tests/test_features.py -v   # 16 tests — indicators & baseline
pytest tests/test_model.py    -v   # 17 tests — train / evaluate / predict / registry
pytest tests/test_api.py      -v   # 18 tests — /health, /ready, /predict

# Quick summary
pytest tests/ -q
```

> `PYTHONPATH=.` is not needed. `conftest.py` adds the project root to `sys.path` automatically.

---

## 16. Port Reference & Troubleshooting

### Default ports

| Service | Port | Verify |
|---|---|---|
| FastAPI | 8000 | `curl http://localhost:8000/health` |
| Metrics exporter | 8001 | `curl http://localhost:8001/metrics` |
| Prometheus | 9090 | http://localhost:9090/targets |
| Grafana | 3000 | http://localhost:3000 (admin / admin) |
| MLflow UI | 5000 | `mlflow ui --port 5000` |

### Common issues

**`ModuleNotFoundError: No module named 'src'`**
```bash
pip install -e .
```

**API returns 503 on `/ready` or `/predict`**
```bash
# Check if a Production model exists
python -m src.models.registry --list

# If empty, train first
./scripts/run_training.sh --auto-promote
```

**Docker: model not found at startup**

Ensure `mlflow.db` exists on the host before running `docker-compose up`. The file is created by the first training run. Also verify both volumes are mounted:
```yaml
volumes:
  - ./mlruns:/app/mlruns
  - ./mlflow.db:/app/mlflow.db
```

**Prometheus target shows DOWN**

The metrics exporter must be running before Prometheus scrapes it. Start Terminal 1 first, confirm `prediction_log_size` appears in `/metrics`, then start Prometheus.

**Drift detection reports 0 features checked**

The prediction log needs ≥ 30 records:
```bash
python scripts/simulate_predictions.py --n 300 --mode drift --label
python -m src.monitoring.drift
```

**Port already in use**
```bash
# Find free ports
for port in 8000 8001 9090 3000; do
    (echo >/dev/tcp/localhost/$port) 2>/dev/null \
        && echo "$port IN USE" || echo "$port FREE"
done

# Override any port — all scripts and commands accept flags
python -m src.monitoring.metrics --port 8003
./scripts/start_prometheus_local.sh --port 9092 --metrics-port 8003
./scripts/install_grafana.sh --port 3002 --prometheus-port 9092
uvicorn src.api.main:app --port 8005
```

**Grafana downloads but exits immediately**
```bash
rm -rf .grafana && rm -f /tmp/grafana-*.tar.gz
./scripts/install_grafana.sh --port 3000 --prometheus-port 9090
# Script prints 7 labelled steps — check which one fails
```

---

## Quick Reference

```bash
# ── Setup (once) ─────────────────────────────────────────────────────────────
git clone <repo> && cd Stock-Price-Prediction-Project
pip install -r requirements.txt && pip install -e .
chmod +x scripts/*.sh

# ── Full pipeline ─────────────────────────────────────────────────────────────
./scripts/run_data_pipeline.sh
./scripts/run_training.sh --auto-promote

# ── Start services (4 terminals) ─────────────────────────────────────────────
python -m src.monitoring.metrics --port 8001               # T1
./scripts/start_prometheus_local.sh --port 9090 \
    --metrics-port 8001                                    # T2
./scripts/install_grafana.sh --port 3000 \
    --prometheus-port 9090                                 # T3
uvicorn src.api.main:app --host 0.0.0.0 --port 8000        # T4

# ── Test traffic ──────────────────────────────────────────────────────────────
python scripts/simulate_predictions.py --n 300 --mode drift --label

# ── Check monitoring ──────────────────────────────────────────────────────────
python -m src.monitoring.drift
python -m src.monitoring.alerting

# ── Retrain ───────────────────────────────────────────────────────────────────
./scripts/run_retrain.sh                # if triggered
./scripts/run_retrain.sh --force        # unconditional

# ── Tests ─────────────────────────────────────────────────────────────────────
pytest tests/ -v

# ── DVC ──────────────────────────────────────────────────────────────────────
dvc repro                               # run only changed stages

# ── Docker ───────────────────────────────────────────────────────────────────
docker-compose up --build
docker-compose down
```