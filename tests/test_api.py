"""
Integration tests for the Sentiment Analysis API.
"""

import pytest
from fastapi.testclient import TestClient

VALID_SENTIMENTS = {"negative", "neutral", "positive"}


def assert_prediction_schema(body: dict, text: str) -> None:
    assert set(body) == {"text", "sentiment", "confidence", "latency_ms"}
    assert body["text"] == text
    assert body["sentiment"] in VALID_SENTIMENTS
    assert isinstance(body["confidence"], float)
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["latency_ms"], (int, float))
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize(
    "text",
    [
        "The company reported record profits and raised its dividend.",
        "The firm filed for bankruptcy after massive losses.",
        "Stocks closed flat on Friday amid low trading volume.",
    ],
)
def test_predict_returns_valid_response(client: TestClient, text: str):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert_prediction_schema(response.json(), text)


def test_predict_batch(client: TestClient):
    texts = [
        "Quarterly earnings beat analyst expectations by a wide margin.",
        "Oil prices surge on supply concerns from the Middle East.",
    ]
    response = client.post("/predict/batch", json={"texts": texts})
    assert response.status_code == 200
    results = response.json()
    assert isinstance(results, list)
    assert len(results) == len(texts)
    for text, result in zip(texts, results):
        assert_prediction_schema(result, text)


def test_predict_batch_empty_list_returns_422(client: TestClient):
    response = client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 422
