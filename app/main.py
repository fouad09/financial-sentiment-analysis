"""
Sentiment Prediction API.

Endpoints:
    GET  /health          — service health status
    POST /predict         — single headline sentiment
    POST /predict/batch   — batch headline sentiment
    GET  /metrics         — Prometheus metrics
"""

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

try:
    from app.utils import load_classifier
except ModuleNotFoundError:
    from utils import load_classifier


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("sentiment-api")

LABEL_MAP = {
    "0": "negative",
    "0.0": "negative",
    "label_0": "negative",
    "1": "neutral",
    "1.0": "neutral",
    "label_1": "neutral",
    "2": "positive",
    "2.0": "positive",
    "label_2": "positive",
}

def _normalize_sentiment(raw_label: str) -> str:
    normalized = str(raw_label).strip().lower()
    if normalized in LABEL_MAP:
        return LABEL_MAP[normalized]
    if normalized.endswith(".0") and normalized[:-2] in LABEL_MAP:
        return LABEL_MAP[normalized[:-2]]
    return normalized

def log(level: str, message: str, **kwargs) -> None:
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level,
        "message": message,
        **kwargs,
    }
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(json.dumps(entry, default=str))


PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total number of prediction requests",
    ["sentiment"],
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_milliseconds",
    "Prediction latency in milliseconds",
    buckets=(5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
)
PREDICTION_ERRORS = Counter(
    "prediction_errors_total",
    "Total number of prediction errors",
)

load_dotenv()

classifiers = {}


class PredictRequest(BaseModel):
    text: str


class PredictBatchRequest(BaseModel):
    texts: list[str]


class PredictionResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    log("INFO", "Loading model...")
    classifiers["sentiment"] = load_classifier()
    log("INFO", "Model loaded successfully")
    yield
    classifiers.clear()
    log("INFO", "Model unloaded")


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)


def _require_model():
    if classifiers.get("sentiment") is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")


def run_predictions(texts: list[str]) -> list[PredictionResult]:
    try:
        for text in texts:
            if len(text) > 2000:
                log(
                    "WARNING",
                    "Input text exceeds 2000 characters and will be truncated",
                    length=len(text),
                )

        pipeline = classifiers.get("sentiment")
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        start = time.perf_counter()
        results = pipeline(texts)
        latency_ms = (time.perf_counter() - start) * 1000

        predictions = []
        for text, result in zip(texts, results):
            sentiment = _normalize_sentiment(result["label"])
            confidence = float(result["score"])
            predictions.append(
                PredictionResult(
                    text=text,
                    sentiment=sentiment,
                    confidence=confidence,
                    latency_ms=latency_ms,
                )
            )
            PREDICTION_LATENCY.observe(latency_ms)
            PREDICTION_REQUESTS.labels(sentiment=sentiment).inc()
            log(
                "INFO",
                "Prediction completed",
                sentiment=sentiment,
                confidence=confidence,
                latency_ms=latency_ms,
            )
        return predictions
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        log("ERROR", "Prediction failed", error=str(exc))
        raise


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    _require_model()
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict(request: PredictRequest):
    _require_model()
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    return run_predictions([request.text])[0]


@app.post("/predict/batch", response_model=list[PredictionResult])
def predict_batch(request: PredictBatchRequest):
    _require_model()
    if not request.texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")
    return run_predictions(request.texts)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
    )
