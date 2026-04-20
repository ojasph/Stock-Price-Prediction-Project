"""
api/routes.py
-------------
All FastAPI route handlers.  Imported and registered in main.py.

Endpoints:
  GET  /health   — liveness probe  (always responds if process is alive)
  GET  /ready    — readiness probe (confirms model is loaded)
  POST /predict  — run inference on a single feature vector
"""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
)
from src.api.utils import PredictionLogger
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

_prediction_logger = PredictionLogger()


# ---------------------------------------------------------------------------
# /health  — liveness
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Returns 200 OK if the API process is running. "
                "Used by Docker / orchestrators to detect crashes.",
)
async def health():
    return HealthResponse(status="ok", version="1.0.0")


# ---------------------------------------------------------------------------
# /ready  — readiness
# ---------------------------------------------------------------------------

@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness probe",
    description="Returns 200 if the model is loaded and ready to serve. "
                "Returns 503 if the model has not been loaded yet.",
)
async def ready(request: Request):
    """
    Checks app.state.model (set at startup in main.py).
    Orchestrators send traffic here only when this returns 200.
    """
    model     = getattr(request.app.state, "model", None)
    model_uri = getattr(request.app.state, "model_uri", None)
    loaded    = model is not None

    if not loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded yet. Retry in a few seconds.",
        )

    return ReadyResponse(
        status       = "ready",
        model_loaded = True,
        model_uri    = model_uri,
    )


# ---------------------------------------------------------------------------
# /predict  — inference
# ---------------------------------------------------------------------------

@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict next-day price direction",
    description=(
        "Accepts a full feature vector (22 features) and returns a binary "
        "prediction: 1 = UP (next-day close > today's close), 0 = DOWN, "
        "along with class probabilities."
    ),
    responses={
        503: {"model": ErrorResponse, "description": "Model not loaded"},
        422: {"description": "Validation error in request body"},
    },
)
async def predict(request: Request, payload: PredictRequest):
    """
    Steps:
      1. Retrieve cached model from app.state.
      2. Run predict / predict_proba.
      3. Log the request + result to the JSONL prediction log.
      4. Return structured response.
    """
    model         = getattr(request.app.state, "model", None)
    model_uri     = getattr(request.app.state, "model_uri", "unknown")
    model_version = getattr(request.app.state, "model_version", "unknown")

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    # Build feature dict from request
    features = payload.model_dump()

    try:
        import pandas as pd
        X     = pd.DataFrame([features])
        pred  = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        prob_up   = float(proba[1])
        prob_down = float(proba[0])
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    # Log every request for the feedback loop (Part E)
    _prediction_logger.log(
        features       = features,
        prediction     = pred,
        probability_up = prob_up,
        probability_down = prob_down,
        model_version  = model_version,
    )

    logger.info(
        f"Predicted: {'UP' if pred == 1 else 'DOWN'} "
        f"(prob_up={prob_up:.3f}) | model={model_version}"
    )

    return PredictResponse(
        prediction       = pred,
        label            = "UP" if pred == 1 else "DOWN",
        probability_up   = prob_up,
        probability_down = prob_down,
        model_version    = model_version,
        predicted_at     = datetime.now(timezone.utc),
    )
