"""
Production monitoring stream for FinBERT sentiment API.

Reads headlines from data/stream.csv, sends them to the /predict endpoint,
and logs aggregated metrics to MLflow every WINDOW_SIZE predictions.

Each observation window logs:
    - Sentiment distribution (% positive, % negative, % neutral)
    - Average confidence score
    - Average latency (ms)

Run from the project root:
    python monitoring/stream.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# 0.0.0.0 is a bind address, not a client address.
_api_host = os.getenv("API_HOST", "localhost")
if _api_host in {"0.0.0.0", "::"}:
    _api_host = "localhost"
API_URL = f"http://{_api_host}:{os.getenv('API_PORT', 8000)}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "finbert-evaluation")
WINDOW_SIZE = 50  # number of predictions per observation window
SLEEP_MS = 100    # delay between requests to simulate real traffic (ms)


def predict(text: str) -> dict:
    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()

def log_window(window: list[dict], window_idx: int) -> None:
    """Log aggregated metrics for one observation window to MLflow."""
    total = len(window)
    if total == 0:
        return

    labels = [str(item["sentiment"]).lower() for item in window]
    metrics = {
        "pct_positive": 100 * labels.count("positive") / total,
        "pct_negative": 100 * labels.count("negative") / total,
        "pct_neutral": 100 * labels.count("neutral") / total,
        "avg_confidence": sum(float(item["confidence"]) for item in window) / total,
        "avg_latency_ms": sum(float(item["latency_ms"]) for item in window) / total,
    }
    mlflow.log_metrics(metrics, step=window_idx)
    print(
        f"Window {window_idx}: "
        f"positive={metrics['pct_positive']:.1f}% "
        f"negative={metrics['pct_negative']:.1f}% "
        f"neutral={metrics['pct_neutral']:.1f}% "
        f"confidence={metrics['avg_confidence']:.3f} "
        f"latency_ms={metrics['avg_latency_ms']:.1f}"
    )


def main():
    headlines = pd.read_csv(os.path.join("data", "stream.csv"))["text"].dropna().tolist()
    if not headlines:
        raise RuntimeError("data/stream.csv has no headlines.")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    window: list[dict] = []
    window_idx = 0
    with mlflow.start_run(run_name="production_monitoring"):
        mlflow.log_params(
            {
                "window_size": WINDOW_SIZE,
                "n_headlines": len(headlines),
                "api_url": API_URL,
            }
        )
        for text in headlines:
            window.append(predict(str(text)))
            if len(window) >= WINDOW_SIZE:
                log_window(window, window_idx)
                window = []
                window_idx += 1
            time.sleep(SLEEP_MS / 1000)
        if window:
            log_window(window, window_idx)


if __name__ == "__main__":
    main()
