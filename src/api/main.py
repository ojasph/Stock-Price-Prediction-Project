# """
# api/main.py
# -----------
# FastAPI application entry point.

# Startup sequence:
#   1. Load project config from configs/config.yaml.
#   2. Set MLflow tracking URI.
#   3. Load the Production model into app.state (so routes share one instance).
#   4. Register all routes.

# Run locally:
#     uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Run in Docker:
#     docker-compose up api
# """

# import mlflow
# import mlflow.sklearn
# from contextlib import asynccontextmanager

# from fastapi import FastAPI
# from fastapi.middleware.cors import CORSMiddleware

# from src.api.routes import router
# from src.api.utils import get_model_uri
# from src.utils.config_loader import load_config
# from src.utils.logger import get_logger

# logger = get_logger(__name__, log_file="artifacts/logs/api.log")


# # ---------------------------------------------------------------------------
# # Lifespan: load model once at startup, release at shutdown
# # ---------------------------------------------------------------------------

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """
#     FastAPI lifespan context manager (replaces deprecated on_event handlers).
#     Model is loaded here once and stored on app.state so every request
#     handler can access it without reloading from disk.

#     Skipped during testing: tests inject app.state.model directly before
#     creating TestClient, so the startup block does nothing when model is
#     already present.
#     """
#     # Allow tests to pre-load app.state.model before lifespan runs
#     if getattr(app.state, "model", None) is not None:
#         yield
#         return

#     cfg = load_config()
#     mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])

#     model_uri     = get_model_uri(cfg)
#     model_version = cfg["api"]["model_version"]

#     logger.info(f"Loading model: {model_uri}")
#     try:
#         model = mlflow.sklearn.load_model(model_uri)
#         app.state.model         = model
#         app.state.model_uri     = model_uri
#         app.state.model_version = model_version
#         logger.info(f"Model loaded successfully ({model_version})")
#     except Exception as exc:
#         # Startup continues — /ready will return 503 until model is available.
#         logger.error(f"Failed to load model at startup: {exc}")
#         app.state.model         = None
#         app.state.model_uri     = None
#         app.state.model_version = "unavailable"

#     yield  # ── application runs here ──

#     logger.info("API shutting down.")


# # ---------------------------------------------------------------------------
# # App factory
# # ---------------------------------------------------------------------------

# def create_app() -> FastAPI:
#     cfg = load_config()

#     app = FastAPI(
#         title       = "Stock Price Prediction API",
#         description = (
#             "Predicts next-day stock price direction (UP / DOWN) using a "
#             "RandomForest model trained and versioned with MLflow."
#         ),
#         version     = cfg["project"]["version"],
#         lifespan    = lifespan,
#         docs_url    = "/docs",
#         redoc_url   = "/redoc",
#     )

#     # CORS — allow all origins in development; restrict in production
#     app.add_middleware(
#         CORSMiddleware,
#         allow_origins     = ["*"],
#         allow_credentials = True,
#         allow_methods     = ["*"],
#         allow_headers     = ["*"],
#     )

#     # Register all routes
#     app.include_router(router)

#     return app


# app = create_app()


# # ---------------------------------------------------------------------------
# # Dev entry point
# # ---------------------------------------------------------------------------

# if __name__ == "__main__":
#     import uvicorn
#     cfg = load_config()
#     uvicorn.run(
#         "src.api.main:app",
#         host    = cfg["api"]["host"],
#         port    = cfg["api"]["port"],
#         reload  = True,
#         log_level = "info",
#     )
"""
api/main.py
-----------
FastAPI application entry point.

Startup sequence:
  1. Load project config from configs/config.yaml.
  2. Set MLflow tracking URI.
  3. Load the Production model into app.state (so routes share one instance).
  4. Register all routes.

Run locally:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

Run in Docker:
    docker-compose up api
"""

import mlflow
import mlflow.sklearn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.api.utils import get_model_uri
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/api.log")


# ---------------------------------------------------------------------------
# Lifespan: load model once at startup, release at shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager (replaces deprecated on_event handlers).
    Model is loaded here once and stored on app.state so every request
    handler can access it without reloading from disk.

    Skipped during testing: tests inject app.state.model directly before
    creating TestClient, so the startup block does nothing when model is
    already present.
    """
    # Allow tests to bypass lifespan entirely.
    # Tests set app.state._testing = True before creating TestClient,
    # which tells lifespan to skip the MLflow load and use whatever
    # app.state.model was already injected (including None for 503 tests).
    if getattr(app.state, "_testing", False):
        yield
        return

    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])

    model_uri     = get_model_uri(cfg)
    model_version = cfg["api"]["model_version"]

    logger.info(f"Loading model: {model_uri}")
    try:
        model = mlflow.sklearn.load_model(model_uri)
        app.state.model         = model
        app.state.model_uri     = model_uri
        app.state.model_version = model_version
        logger.info(f"Model loaded successfully ({model_version})")
    except Exception as exc:
        # Startup continues — /ready will return 503 until model is available.
        logger.error(f"Failed to load model at startup: {exc}")
        app.state.model         = None
        app.state.model_uri     = None
        app.state.model_version = "unavailable"

    yield  # ── application runs here ──

    logger.info("API shutting down.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    cfg = load_config()

    app = FastAPI(
        title       = "Stock Price Prediction API",
        description = (
            "Predicts next-day stock price direction (UP / DOWN) using a "
            "RandomForest model trained and versioned with MLflow."
        ),
        version     = cfg["project"]["version"],
        lifespan    = lifespan,
        docs_url    = "/docs",
        redoc_url   = "/redoc",
    )

    # CORS — allow all origins in development; restrict in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins     = ["*"],
        allow_credentials = True,
        allow_methods     = ["*"],
        allow_headers     = ["*"],
    )

    # Register all routes
    app.include_router(router)

    return app


app = create_app()


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    cfg = load_config()
    uvicorn.run(
        "src.api.main:app",
        host    = cfg["api"]["host"],
        port    = cfg["api"]["port"],
        reload  = True,
        log_level = "info",
    )
