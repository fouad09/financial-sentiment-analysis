"""
Promote the latest version of the registered model to Production
if the weighted F1 score from the most recent evaluation run exceeds
the required threshold.

Run:
    python scripts/promote.py
"""
# 1. Read the F1 threshold from params.yaml.
# 2. Fetch f1_weighted from the most recent MLflow evaluation run.
# 3. Promote the latest model version to the "production" alias if it qualifies.
# 4. Print a clear message when the model does not qualify.

import os

import yaml
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

load_dotenv(override=True)

PRODUCTION_ALIAS = "production"


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)["promote"]


def get_latest_f1(client: MlflowClient, experiment_name: str) -> tuple[str, float]:
    """
    Return the run_id and f1_weighted of the most recent evaluation run.
    """
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"MLflow experiment not found: '{experiment_name}'")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            "and attributes.run_name = 'evaluate_test_set'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(
            f"No finished evaluation runs found in experiment '{experiment_name}'."
        )

    latest_run = runs[0]
    f1_weighted = latest_run.data.metrics.get("f1_weighted")
    if f1_weighted is None:
        raise KeyError(
            f"Metric 'f1_weighted' missing on run '{latest_run.info.run_id}'."
        )

    return latest_run.info.run_id, float(f1_weighted)


def promote(client: MlflowClient, model_name: str) -> str:
    """Assign the production alias to the latest registered model version."""
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(f"No registered versions found for model '{model_name}'.")

    latest_version = str(max(versions, key=lambda version: int(version.version)).version)
    client.set_registered_model_alias(
        name=model_name,
        alias=PRODUCTION_ALIAS,
        version=latest_version,
    )
    return latest_version


def main():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME")
    model_name = os.getenv("MODEL_NAME")

    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is not configured")
    if not experiment_name:
        raise ValueError("MLFLOW_EXPERIMENT_NAME is not configured")
    if not model_name:
        raise ValueError("MODEL_NAME is not configured")

    threshold = float(load_params()["f1_threshold"])
    client = MlflowClient(tracking_uri=tracking_uri)
    run_id, f1_weighted = get_latest_f1(client, experiment_name)

    print(
        f"Latest run {run_id}: f1_weighted={f1_weighted:.4f} "
        f"(threshold={threshold:.4f})"
    )
    if f1_weighted >= threshold:
        version = promote(client, model_name)
        print(
            f"Promoted '{model_name}' version {version} to alias '{PRODUCTION_ALIAS}'."
        )
    else:
        print(
            f"Model did not qualify for '{PRODUCTION_ALIAS}': "
            f"f1_weighted {f1_weighted:.4f} < {threshold:.4f}"
        )


if __name__ == "__main__":
    main()