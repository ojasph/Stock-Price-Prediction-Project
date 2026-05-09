"""
frontend/predict_app.py
-----------------------
Simple Flask app for stock price direction prediction.

Fetches today's AAPL features automatically, sends them to the
FastAPI /predict endpoint, and shows UP / DOWN with confidence.

Run:
    cd ~/Stock-Price-Prediction-Project
    python frontend/predict_app.py

Open: http://localhost:5050
Requires FastAPI on: http://localhost:8000
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
import yfinance as yf
import pandas as pd
import numpy as np
from flask import Flask, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.indicators import (
    atr, bollinger_bands, lag_features,
    log_return, macd, pct_return,
    rolling_volatility, rsi, sma,
)

app   = Flask(__name__)
API   = "http://localhost:8001"


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def get_features(ticker: str) -> tuple[dict, str]:
    """
    Download recent OHLCV and compute all 22 features.
    Returns (features_dict, date_used).
    """
    end   = datetime.today() + timedelta(days=1)
    start = end - timedelta(days=120)

    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.sort_index().dropna()

    if df.empty:
        raise ValueError(f"No data returned for {ticker}.")

    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"].astype(float)

    s5   = sma(close, 5)
    s20  = sma(close, 20)
    lr   = log_return(close)
    lags = lag_features(lr, [1, 2, 3, 5])
    mac  = macd(close)
    bb   = bollinger_bands(close)

    features_df = pd.DataFrame({
        "log_return":       lr,
        "pct_return":       pct_return(close),
        "sma_5":            s5,
        "close_to_sma_5":   close / s5 - 1,
        "sma_20":           s20,
        "close_to_sma_20":  close / s20 - 1,
        "rsi":              rsi(close, 14),
        "macd_line":        mac["macd_line"],
        "macd_signal":      mac["macd_signal"],
        "macd_hist":        mac["macd_hist"],
        "bb_upper":         bb["bb_upper"],
        "bb_mid":           bb["bb_mid"],
        "bb_lower":         bb["bb_lower"],
        "bb_width":         bb["bb_width"],
        "atr":              atr(high, low, close),
        "volatility":       rolling_volatility(close, 10),
        "volume_sma_5":     sma(volume, 5),
        "volume_ratio":     volume / sma(volume, 5),
        "log_return_lag1":  lags["log_return_lag1"],
        "log_return_lag2":  lags["log_return_lag2"],
        "log_return_lag3":  lags["log_return_lag3"],
        "log_return_lag5":  lags["log_return_lag5"],
    }).dropna()

    last_row  = features_df.iloc[-1]
    date_used = features_df.index[-1].strftime("%Y-%m-%d")
    feats     = {k: round(float(v), 6) for k, v in last_row.items()}
    return feats, date_used


# ---------------------------------------------------------------------------
# HTML helpers — pure Python strings, no template files
# ---------------------------------------------------------------------------

def page(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <style>
    body      {{ font-family: monospace; max-width: 620px;
                margin: 60px auto; padding: 0 20px; background: #f9f9f9; color: #222; }}
    h1        {{ font-size: 1.4rem; border-bottom: 2px solid #222; padding-bottom: 8px; }}
    form      {{ margin-top: 24px; }}
    label     {{ display: block; margin-bottom: 6px; font-weight: bold; }}
    input[type=text] {{ padding: 8px 12px; font-family: monospace;
                        font-size: 1rem; border: 1px solid #aaa;
                        border-radius: 4px; width: 160px; }}
    button    {{ margin-top: 16px; padding: 10px 28px; font-size: 1rem;
                font-family: monospace; background: #222; color: #fff;
                border: none; border-radius: 4px; cursor: pointer; display: block; }}
    button:hover {{ background: #444; }}
    .result   {{ margin-top: 32px; padding: 20px 24px;
                border-radius: 6px; border: 1px solid #ccc; background: #fff; }}
    .up       {{ border-left: 6px solid #2a9d2a; }}
    .down     {{ border-left: 6px solid #cc2222; }}
    .dir      {{ font-size: 2rem; font-weight: bold; margin-bottom: 6px; }}
    .up .dir  {{ color: #2a9d2a; }}
    .down .dir{{ color: #cc2222; }}
    .conf     {{ font-size: 1rem; margin-bottom: 4px; }}
    .meta     {{ font-size: 0.8rem; color: #777; margin-top: 10px; }}
    .error    {{ margin-top: 24px; padding: 16px; background: #fff3f3;
                border: 1px solid #e88; border-radius: 6px; color: #900; }}
    .hint     {{ font-size: 0.8rem; color: #555; margin-top: 6px; }}
  </style>
</head>
<body>
  <h1>Stock Price Predictor</h1>
  {body}
</body>
</html>"""


def form_html(ticker: str = "AAPL", message: str = "") -> str:
    return f"""
  <p>Enter a ticker symbol. The app fetches today's market data,
  computes all technical indicators automatically, and asks the
  AI model whether tomorrow's price will go <b>UP</b> or <b>DOWN</b>.</p>
  {message}
  <form method="POST" action="/predict">
    <label for="ticker">Ticker symbol</label>
    <input type="text" id="ticker" name="ticker"
           value="{ticker}" maxlength="8" required>
    <div class="hint">Examples: AAPL &nbsp; MSFT &nbsp; TSLA &nbsp; NVDA</div>
    <button type="submit">Predict ▶</button>
  </form>"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    # Check if FastAPI is reachable
    try:
        r = requests.get(f"{API}/health", timeout=2)
        if r.status_code == 200:
            msg = ""
        else:
            msg = '<p class="error">⚠ FastAPI returned an unexpected status. Check http://localhost:8000/health.</p>'
    except requests.ConnectionError:
        msg = '<p class="error">⚠ Cannot reach FastAPI at http://localhost:8000. ' \
              'Start it with: <code>uvicorn src.api.main:app --host 0.0.0.0 --port 8000</code></p>'

    return page("Stock Predictor", form_html(message=msg))


@app.route("/predict", methods=["POST"])
def predict():
    ticker = request.form.get("ticker", "AAPL").strip().upper()

    # Step 1 — compute features
    try:
        features, date_used = get_features(ticker)
    except Exception as e:
        body = form_html(ticker=ticker,
                         message=f'<p class="error">Could not fetch data for <b>{ticker}</b>: {e}</p>')
        return page("Stock Predictor", body)

    # Step 2 — call FastAPI /predict
    try:
        resp = requests.post(f"{API}/predict", json=features, timeout=10)
    except requests.ConnectionError:
        body = form_html(ticker=ticker,
                         message='<p class="error">Cannot reach FastAPI at http://localhost:8000. '
                                 'Start it first.</p>')
        return page("Stock Predictor", body)

    if not resp.ok:
        body = form_html(ticker=ticker,
                         message=f'<p class="error">API error {resp.status_code}: {resp.text[:200]}</p>')
        return page("Stock Predictor", body)

    data = resp.json()

    # Validate response fields
    if "prediction" not in data:
        body = form_html(ticker=ticker,
                         message=f'<p class="error">Unexpected response: {str(data)[:200]}</p>')
        return page("Stock Predictor", body)

    direction  = data["label"]           # "UP" or "DOWN"
    prob_up    = data["probability_up"]
    prob_down  = data["probability_down"]
    model_ver  = data.get("model_version", "Production")
    css_class  = "up" if direction == "UP" else "down"

    # Confidence = probability of the predicted class
    confidence = prob_up if direction == "UP" else prob_down

    result_html = f"""
  <div class="result {css_class}">
    <div class="dir">{"▲" if direction == "UP" else "▼"} {direction}</div>
    <div class="conf">Confidence: <b>{confidence * 100:.1f}%</b></div>
    <div class="conf">↑ UP &nbsp; {prob_up * 100:.1f}% &nbsp;&nbsp;
                      ↓ DOWN &nbsp; {prob_down * 100:.1f}%</div>
    <div class="meta">
      Ticker: {ticker} &nbsp;|&nbsp;
      Features from: {date_used} &nbsp;|&nbsp;
      Model: {model_ver}
    </div>
  </div>
  <form method="POST" action="/predict" style="margin-top:24px;">
    <input type="hidden" name="ticker" value="{ticker}">
    <button type="submit">Predict again ▶</button>
  </form>
  <p style="margin-top:12px; font-size:0.85rem;">
    <a href="/">← Try a different ticker</a>
  </p>"""

    return page(f"{ticker} — {direction}", result_html)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\nStock Price Predictor")
    print("Open: http://localhost:5050")
    print(f"FastAPI expected at: {API}\n")
    app.run(host="0.0.0.0", port=5050, debug=False)