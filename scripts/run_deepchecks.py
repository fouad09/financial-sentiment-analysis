"""
Model quality check (drift) using deepchecks

Run:
    python scripts/run_deepchecks.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import yaml
from deepchecks.nlp import TextData
from deepchecks.nlp.checks import PredictionDrift, PropertyDrift
from dotenv import load_dotenv

from app.utils import load_classifier

load_dotenv()


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)["deepchecks"]


def run_predictions(classifier, texts: list[str]) -> list[str]:
    results = classifier(texts, batch_size=32)
    return [r["label"] for r in results]


def main():
    params = load_params()
    property_drift_threshold = params["property_drift_threshold"]
    prediction_drift_threshold = params["prediction_drift_threshold"]

    print("Loading production model...")

    classifier = load_classifier()

    stream_df = pd.read_csv("data/stream.csv")
    test_df = pd.read_csv("data/test.csv")

    stream_texts = stream_df["text"].astype(str).tolist()
    test_texts = test_df["text"].astype(str).tolist()

    test_dataset = TextData(raw_text=test_texts, task_type="text_classification", name="test")
    stream_dataset = TextData(raw_text=stream_texts, task_type="text_classification", name="stream")
    print("Calculating builtin NLP properties...")
    test_dataset.calculate_builtin_properties(include_properties=["Sentiment"])
    stream_dataset.calculate_builtin_properties(include_properties=["Sentiment"])

    property_result = PropertyDrift(properties=["Sentiment"]).run(
        test_dataset,
        stream_dataset,
        with_display=False,
    )
    sentiment_drift = float(property_result.value["Sentiment"]["Drift score"])
    print(
        f"Sentiment property drift: {sentiment_drift:.4f} "
        f"(threshold={property_drift_threshold})"
    )
    if sentiment_drift > property_drift_threshold:
        print(
            f"ERROR: Sentiment property drift {sentiment_drift:.4f} exceeds "
            f"threshold {property_drift_threshold}."
        )
        sys.exit(1)

    print("Running predictions for prediction drift...")
    test_predictions = run_predictions(classifier, test_texts)
    stream_predictions = run_predictions(classifier, stream_texts)
    prediction_check = PredictionDrift().add_condition_drift_score_less_than(
        max_allowed_drift_score=prediction_drift_threshold,
    )
    prediction_result = prediction_check.run(
        test_dataset,
        stream_dataset,
        train_predictions=test_predictions,
        test_predictions=stream_predictions,
        model_classes=["negative", "neutral", "positive"],
        with_display=False,
    )
    prediction_drift = prediction_result.value["Drift score"]
    if isinstance(prediction_drift, dict):
        prediction_drift = max(float(score) for score in prediction_drift.values())
    else:
        prediction_drift = float(prediction_drift)
    print(
        f"Prediction drift: {prediction_drift:.4f} "
        f"(threshold={prediction_drift_threshold})"
    )
    if not prediction_result.passed_conditions():
        print(
            f"ERROR: Prediction drift {prediction_drift:.4f} exceeds "
            f"threshold {prediction_drift_threshold}."
        )
        sys.exit(1)

    print("Deepchecks passed: property drift and prediction drift are within thresholds.")


if __name__ == "__main__":
    main()
