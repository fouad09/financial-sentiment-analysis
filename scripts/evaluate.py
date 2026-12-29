"""
Evaluate sentiment model on the test set and register it
in the MLflow Model Registry.

Run:
    python scripts/evaluate.py
"""

import os
import json
from importlib.metadata import version

import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
import mlflow
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

load_dotenv(override=True)

def load_test_data(test_path: str) -> tuple[list[str], list[str]]:
    df = pd.read_csv(test_path)
    return df["text"].tolist(), df["label"].tolist()


def build_classifier(model_id: str):
    print(f"Loading {model_id}...")

    # Download original config
    config_path = hf_hub_download(
        repo_id=model_id,
        filename="config.json"
    )

    # Read configuration without parsing it through Transformers
    with open(config_path, "r") as f:
        config_data = json.load(f)

    # Fix invalid labels
    config_data["id2label"] = {
        0: "negative",
        1: "neutral",
        2: "positive",
    }

    config_data["label2id"] = {
        "negative": 0,
        "neutral": 1,
        "positive": 2,
    }

    # Save corrected configuration
    fixed_config_path = "data/fixed_config"
    os.makedirs(fixed_config_path, exist_ok=True)

    with open(os.path.join(fixed_config_path, "config.json"), "w") as f:
        json.dump(config_data, f)

    # Load corrected configuration
    config = AutoConfig.from_pretrained(fixed_config_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        config=config,
    )

    tokenizer = AutoTokenizer.from_pretrained(
       model_id,
        config=config
    )

    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        truncation=True,
        max_length=512,
    )

def run_inference(classifier, texts: list[str]) -> list[str]:
    print(f"Running inference on {len(texts)} samples...")
    results = classifier(texts, batch_size=32)
    return [r["label"] for r in results]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
    }


def main():
    model_id = os.getenv("HF_MODEL_ID", "baptle/FinBERT_market_based")
    test_path = os.path.join("data", "test.csv")

    texts, y_true = load_test_data(test_path)
    classifier = build_classifier(model_id)
    y_pred = run_inference(classifier, texts)
    metrics = compute_metrics(y_true, y_pred)

    print("\nEvaluation Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    # set tracking URI & experiment name
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME")
    registered_model_name = os.getenv("MODEL_NAME")

    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is not configured")

    if not experiment_name:
        raise ValueError("MLFLOW_EXPERIMENT_NAME is not configured")

    if not registered_model_name:
        raise ValueError("MODEL_NAME is not configured")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # Save classification report
    report_path = "classification_report.txt"

    with open(report_path, "w") as f:
        f.write(classification_report(y_true, y_pred))

    with mlflow.start_run(run_name="evaluate_test_set"):
        mlflow.log_params(
            {
                "model_id": model_id,
                "test_samples": len(texts),
                "test_path": test_path,
            }
        )

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log artifacts
        mlflow.log_artifact(report_path)

        # MLflow 2.16 imports FlaxPreTrainedModel to detect the engine. Transformers 5
        # removed that symbol, so inference falls back to TensorFlow and crashes.
        mlflow.transformers.log_model(
            transformers_model=classifier,
            artifact_path="model",
            registered_model_name=registered_model_name,
            pip_requirements=[
                f"transformers=={version('transformers')}",
                f"torch=={version('torch')}",
                f"torchvision=={version('torchvision')}",
            ],
        )

    print("\nModel successfully evaluated and registered in MLflow!")

if __name__ == "__main__":
    main()
