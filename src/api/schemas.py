"""
api/schemas.py
--------------
Pydantic v2 models for all API request and response payloads.
Keeping schemas separate from route logic makes them independently testable
and auto-documents the OpenAPI spec cleanly.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """
    Feature vector for a single prediction request.
    All 22 features produced by the feature engineering pipeline are required.
    Field names match exactly what build_features.py writes to the CSV.
    """

    # --- Returns ---
    log_return:  float = Field(..., description="Daily log return ln(P_t / P_{t-1})")
    pct_return:  float = Field(..., description="Simple percentage return")

    # --- Moving averages ---
    sma_5:            float = Field(..., description="5-day simple moving average of Close")
    close_to_sma_5:   float = Field(..., description="Close / SMA_5 - 1  (normalised distance)")
    sma_20:           float = Field(..., description="20-day simple moving average of Close")
    close_to_sma_20:  float = Field(..., description="Close / SMA_20 - 1")

    # --- Momentum ---
    rsi:          float = Field(..., ge=0, le=100, description="RSI(14) in [0, 100]")
    macd_line:    float = Field(..., description="MACD line (EMA12 - EMA26)")
    macd_signal:  float = Field(..., description="MACD signal line (EMA9 of MACD line)")
    macd_hist:    float = Field(..., description="MACD histogram (macd_line - macd_signal)")

    # --- Bollinger Bands ---
    bb_upper:  float = Field(..., description="Bollinger upper band")
    bb_mid:    float = Field(..., description="Bollinger middle band (SMA20)")
    bb_lower:  float = Field(..., description="Bollinger lower band")
    bb_width:  float = Field(..., description="Band width = (upper - lower) / mid")

    # --- Volatility ---
    atr:        float = Field(..., description="Average True Range (14-period)")
    volatility: float = Field(..., description="Rolling annualised volatility (10-day)")

    # --- Volume ---
    volume_sma_5:  float = Field(..., description="5-day SMA of volume")
    volume_ratio:  float = Field(..., description="Current volume / volume_sma_5")

    # --- Lag features ---
    log_return_lag1: float = Field(..., description="log_return lagged by 1 day")
    log_return_lag2: float = Field(..., description="log_return lagged by 2 days")
    log_return_lag3: float = Field(..., description="log_return lagged by 3 days")
    log_return_lag5: float = Field(..., description="log_return lagged by 5 days")

    model_config = {"json_schema_extra": {
        "example": {
            "log_return": 0.0123,
            "pct_return": 0.0124,
            "sma_5": 182.5,
            "close_to_sma_5": 0.005,
            "sma_20": 180.0,
            "close_to_sma_20": 0.014,
            "rsi": 58.3,
            "macd_line": 1.2,
            "macd_signal": 0.9,
            "macd_hist": 0.3,
            "bb_upper": 190.0,
            "bb_mid": 180.0,
            "bb_lower": 170.0,
            "bb_width": 0.111,
            "atr": 3.4,
            "volatility": 0.21,
            "volume_sma_5": 55000000.0,
            "volume_ratio": 1.1,
            "log_return_lag1": 0.008,
            "log_return_lag2": -0.003,
            "log_return_lag3": 0.011,
            "log_return_lag5": 0.005,
        }
    }}


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class PredictResponse(BaseModel):
    """Prediction result returned by POST /predict."""
    prediction:       int   = Field(..., description="0 = DOWN, 1 = UP")
    label:            Literal["UP", "DOWN"]
    probability_up:   float = Field(..., ge=0.0, le=1.0)
    probability_down: float = Field(..., ge=0.0, le=1.0)
    model_version:    str   = Field(..., description="MLflow model version used")
    predicted_at:     datetime


class HealthResponse(BaseModel):
    """Response for GET /health — basic liveness check."""
    status:  Literal["ok"]
    version: str


class ReadyResponse(BaseModel):
    """Response for GET /ready — readiness check (model loaded?)."""
    status:       Literal["ready", "not_ready"]
    model_loaded: bool
    model_uri:    str | None = None


class ErrorResponse(BaseModel):
    """Standard error envelope."""
    error:   str
    detail:  str | None = None
