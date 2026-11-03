from __future__ import annotations
import math
import logging
import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.validation.validate_data import main as validate_main

from scripts import run_experiments as experiments

from src.validation.paired_bootstrap import (
    paired_bootstrap_ap_difference,
)


logger = logging.getLogger(__name__)

MODEL_NAME = experiments.REGISTERED_MODEL_NAME
EXPERIMENT_NAME = experiments.EXPERIMENT_NAME


def configure_mlflow() -> None:
    mlflow.set_tracking_uri(experiments.TRACKING_URI)


def ingest_data() -> dict:
    """Verify that the raw datasets are available for validation."""

    from src.ingestion.load_data import (
        TRANSACTION_PATH,
        IDENTITY_PATH,
    )

    for dataset_path in (TRANSACTION_PATH, IDENTITY_PATH):
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Required dataset not found: {dataset_path}"
            )

        if dataset_path.stat().st_size == 0:
            raise ValueError(
                f"Required dataset is empty: {dataset_path}"
            )

    result = {
        "status": "success",
        "stage": "ingestion",
        "transaction_file_bytes": TRANSACTION_PATH.stat().st_size,
        "identity_file_bytes": IDENTITY_PATH.stat().st_size,
    }

    logger.info("Raw dataset availability check passed: %s", result)
    return result


def validate_data() -> dict:
    validate_main()
    return {"status": "success", "stage": "validation"}



def engineer_features() -> dict:
    """Validate the selected feature manifest and dataset schemas."""

    transaction_path = (
        experiments.ROOT / "data" / "raw" / "train_transaction.csv"
    )
    identity_path = (
        experiments.ROOT / "data" / "raw" / "train_identity.csv"
    )
    feature_path = (
        experiments.ROOT / "docs" / "validated_selected_features.csv"
    )

    # Verify that all required files exist and are non-empty.
    for path in (transaction_path, identity_path, feature_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

        if path.stat().st_size == 0:
            raise ValueError(f"Required file is empty: {path}")

    # Read only the feature manifest.
    feature_df = experiments.pd.read_csv(
        feature_path,
        usecols=["feature"],
    )

    if feature_df["feature"].isna().any():
        raise ValueError("Feature manifest contains missing names.")

    feature_names = feature_df["feature"].astype(str).tolist()

    if not feature_names:
        raise ValueError("Feature manifest contains no features.")

    if any(not name.strip() for name in feature_names):
        raise ValueError("Feature manifest contains blank feature names.")

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Feature manifest contains duplicate features.")

    # Read CSV headers only. No transaction records are loaded.
    transaction_columns = set(
        experiments.pd.read_csv(transaction_path, nrows=0).columns
    )
    identity_columns = set(
        experiments.pd.read_csv(identity_path, nrows=0).columns
    )

    required_transaction = {
        "TransactionID",
        experiments.TIME_COLUMN,
        experiments.TARGET_COLUMN,
    }

    missing_transaction = required_transaction - transaction_columns

    if missing_transaction:
        raise ValueError(
            "Missing required transaction columns: "
            f"{sorted(missing_transaction)}"
        )

    if "TransactionID" not in identity_columns:
        raise ValueError(
            "Identity dataset is missing TransactionID."
        )

    available_columns = transaction_columns | identity_columns
    missing_features = set(feature_names) - available_columns

    if missing_features:
        raise ValueError(
            "Selected features missing from datasets: "
            f"{sorted(missing_features)}"
        )

    result = {
        "status": "success",
        "feature_count": len(feature_names),
        "transaction_feature_count": sum(
            name in transaction_columns for name in feature_names
        ),
        "identity_feature_count": sum(
            name in identity_columns and name not in transaction_columns
            for name in feature_names
        ),
        "split_strategy": "chronological_70_15_15",
    }

    logger.info("Feature schema validation passed: %s", result)

    return result



def train_candidate() -> dict:
    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = experiments.load_cached_training_data()
    lineage = experiments.get_lineage()

    model_names = [
        "logistic_regression",
        "lightgbm",
        "random_forest",
    ]

    results = [
        experiments.train_experiment(name, data, lineage)
        for name in model_names
    ]

    winner = max(
        results,
        key=lambda item: item["validation_average_precision"],
    )

    logger.info(
        "Selected candidate %s with validation AP %.6f",
        winner["model_name"],
        winner["validation_average_precision"],
    )

    return {
        "model_name": winner["model_name"],
        "run_id": winner["run_id"],
        "validation_average_precision": float(
            winner["validation_average_precision"]
        ),
        "validation_recall_at_precision_target": float(
            winner["validation_recall_at_precision_target"]
        ),
        "threshold": float(winner["threshold"]),
    }


def evaluate_candidate(candidate: dict) -> dict:
    configure_mlflow()

    data = experiments.load_cached_evaluation_data()
    lineage = experiments.get_lineage()

    summary = experiments.evaluate_winner(
        winner=candidate,
        data=data,
        lineage=lineage,
        register_model=False,
    )

    test_ap = float(
        summary["test_metrics"]["average_precision"]
    )

    logger.info(
        "Candidate %s held-out AP: %.6f",
        candidate["run_id"],
        test_ap,
    )

    return {
        "run_id": candidate["run_id"],
        "model_name": candidate["model_name"],
        "test_average_precision": test_ap,
        "validation_average_precision": float(
            candidate["validation_average_precision"]
        ),
    }



def quality_gate(candidate: dict) -> dict:
    """Compare candidate and champion using paired bootstrap on validation data."""
    configure_mlflow()

    minimum_improvement = float(
        os.getenv("FRAUDGUARD_MIN_AP_IMPROVEMENT", "0.001")
    )

    if minimum_improvement < 0:
        raise ValueError(
            "FRAUDGUARD_MIN_AP_IMPROVEMENT cannot be negative"
        )

    data = experiments.load_cached_validation_data()
    y_valid = data["y_valid"]
    valid_df = data["valid_df"]

    client = MlflowClient(
        tracking_uri=experiments.TRACKING_URI
    )

    # Fail closed if the champion is absent or cannot be loaded.
    champion_uri = f"models:/{MODEL_NAME}@champion"
    champion = mlflow.sklearn.load_model(champion_uri)

    candidate_uri = f"runs:/{candidate['run_id']}/model"
    challenger = mlflow.sklearn.load_model(candidate_uri)

    # Both bundles receive the original validation dataframe.
    champion_probabilities = champion.predict_proba(valid_df)[:, 1]
    candidate_probabilities = challenger.predict_proba(valid_df)[:, 1]

    # Paired bootstrap: both models use identical sampled row indices.
    bootstrap_result = paired_bootstrap_ap_difference(
        y_true=y_valid,
        champion_scores=champion_probabilities,
        challenger_scores=candidate_probabilities,
        n_resamples=1000,
        confidence_level=0.95,
        random_state=42,
    )

    champion_ap = bootstrap_result["champion_ap"]
    candidate_ap = bootstrap_result["challenger_ap"]

    required_ap = champion_ap + minimum_improvement

    practical_improvement_passed = candidate_ap >= required_ap
    statistical_improvement_passed = (
        bootstrap_result["bootstrap_ci_lower"] > 0
    )

    passed = (
        practical_improvement_passed
        and statistical_improvement_passed
    )

    result = {
        "passed": passed,
        "candidate_run_id": candidate["run_id"],
        "evaluation_split": "validation",
        "candidate_average_precision": candidate_ap,
        "champion_average_precision": champion_ap,
        "required_average_precision": required_ap,
        "minimum_improvement": minimum_improvement,
        "ap_improvement": bootstrap_result["ap_improvement"],
        "bootstrap_ci_lower": bootstrap_result["bootstrap_ci_lower"],
        "bootstrap_ci_upper": bootstrap_result["bootstrap_ci_upper"],
        "bootstrap_mean_improvement": (
            bootstrap_result["bootstrap_mean_improvement"]
        ),
        "bootstrap_std_improvement": (
            bootstrap_result["bootstrap_std_improvement"]
        ),
        "bootstrap_resamples": bootstrap_result["bootstrap_resamples"],
        "confidence_level": bootstrap_result["confidence_level"],
        "bootstrap_random_state": bootstrap_result["random_state"],
        "practical_improvement_passed": practical_improvement_passed,
        "statistical_improvement_passed": statistical_improvement_passed,
    }

    # Preserve existing MLflow metrics.
    client.log_metric(
        candidate["run_id"],
        "quality_gate_candidate_average_precision",
        candidate_ap,
    )
    client.log_metric(
        candidate["run_id"],
        "quality_gate_champion_average_precision",
        champion_ap,
    )

    # Record bootstrap evidence.
    client.log_metric(
        candidate["run_id"],
        "quality_gate_ap_improvement",
        bootstrap_result["ap_improvement"],
    )
    client.log_metric(
        candidate["run_id"],
        "quality_gate_bootstrap_ci_lower",
        bootstrap_result["bootstrap_ci_lower"],
    )
    client.log_metric(
        candidate["run_id"],
        "quality_gate_bootstrap_ci_upper",
        bootstrap_result["bootstrap_ci_upper"],
    )
    client.log_metric(
        candidate["run_id"],
        "quality_gate_bootstrap_std",
        bootstrap_result["bootstrap_std_improvement"],
    )

    client.set_tag(
        candidate["run_id"],
        "quality_gate_passed",
        str(passed).lower(),
    )
    client.set_tag(
        candidate["run_id"],
        "quality_gate_statistically_significant",
        str(statistical_improvement_passed).lower(),
    )

    logger.info("Quality gate result: %s", result)
    return result




def register_candidate(candidate: dict, gate: dict) -> dict:
    """Register and promote a candidate only after a valid quality gate."""

    # Validate candidate metadata.
    if not isinstance(candidate, dict) or not candidate.get("run_id"):
        raise ValueError(
            "Candidate registration blocked: invalid candidate metadata"
        )

    # Validate the quality-gate decision.
    if not isinstance(gate, dict) or gate.get("passed") is not True:
        raise ValueError(
            "Candidate registration blocked: quality gate did not pass"
        )

    # Ensure the gate approved this exact candidate.
    if gate.get("candidate_run_id") != candidate["run_id"]:
        raise ValueError(
            "Candidate registration blocked: quality-gate run ID mismatch"
        )

    if gate.get("evaluation_split") != "validation":
        raise ValueError(
            "Candidate registration blocked: unexpected evaluation split"
        )

    # Validate all metrics before touching the registry.
    try:
        candidate_ap = float(gate["candidate_average_precision"])
        champion_ap = float(gate["champion_average_precision"])
        required_ap = float(gate["required_average_precision"])
        minimum_improvement = float(gate["minimum_improvement"])

        ap_improvement = float(gate["ap_improvement"])
        ci_lower = float(gate["bootstrap_ci_lower"])
        ci_upper = float(gate["bootstrap_ci_upper"])
        confidence_level = float(gate["confidence_level"])
        bootstrap_resamples = int(gate["bootstrap_resamples"])

    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Candidate registration blocked: invalid gate metrics"
        ) from exc

    metrics = (
        candidate_ap,
        champion_ap,
        required_ap,
        minimum_improvement,
        ap_improvement,
        ci_lower,
        ci_upper,
        confidence_level,
    )

    if not all(math.isfinite(value) for value in metrics):
        raise ValueError(
            "Candidate registration blocked: non-finite gate metrics"
        )

    if (
        not 0.0 <= candidate_ap <= 1.0
        or not 0.0 <= champion_ap <= 1.0
        or not 0.0 <= required_ap <= 1.0
        or minimum_improvement < 0.0
        or not -1.0 <= ap_improvement <= 1.0
        or not -1.0 <= ci_lower <= 1.0
        or not -1.0 <= ci_upper <= 1.0
        or not 0.0 < confidence_level < 1.0
        or bootstrap_resamples < 100
    ):
        raise ValueError(
            "Candidate registration blocked: metrics outside valid ranges"
        )

    if ci_lower > ci_upper:
        raise ValueError(
            "Candidate registration blocked: invalid confidence interval"
        )

    if not math.isclose(
        required_ap,
        champion_ap + minimum_improvement,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Candidate registration blocked: inconsistent gate threshold"
        )

    if not math.isclose(
        ap_improvement,
        candidate_ap - champion_ap,
        rel_tol=0.0,
        abs_tol=1e-10,
    ):
        raise ValueError(
            "Candidate registration blocked: inconsistent AP improvement"
        )

    if candidate_ap < required_ap:
        raise ValueError(
            "Candidate registration blocked: candidate is below threshold"
        )

    if ci_lower <= 0:
        raise ValueError(
            "Candidate registration blocked: bootstrap confidence interval "
            "does not establish positive improvement"
        )

    if gate.get("practical_improvement_passed") is not True:
        raise ValueError(
            "Candidate registration blocked: practical improvement failed"
        )

    if gate.get("statistical_improvement_passed") is not True:
        raise ValueError(
            "Candidate registration blocked: statistical improvement failed"
        )

    if gate.get("passed") is not True:
        raise ValueError(
            "Candidate registration blocked: combined quality gate failed"
        )


    # All gate checks passed. Registry mutations start here.
    configure_mlflow()

    client = MlflowClient(
        tracking_uri=experiments.TRACKING_URI
    )

    registered = mlflow.register_model(
        model_uri=f"runs:/{candidate['run_id']}/model",
        name=MODEL_NAME,
        await_registration_for=120,
    )

    version = str(registered.version)

    # Confirm registration completed successfully.
    model_version = client.get_model_version(
        name=MODEL_NAME,
        version=version,
    )

    if model_version.status != "READY":
        raise RuntimeError(
            "Candidate registration blocked: model version "
            f"{version} is not READY (status={model_version.status})."
        )

    # Update metadata before changing the champion alias.
    client.update_model_version(
        name=MODEL_NAME,
        version=version,
        description=(
            "Promoted by the FraudGuard Airflow quality gate. "
            f"Candidate AP={candidate_ap:.6f}; "
            f"previous champion AP={champion_ap:.6f}; "
            f"AP improvement={ap_improvement:.6f}; "
            f"95% bootstrap CI=[{ci_lower:.6f}, {ci_upper:.6f}]."
        ),
    )

    # Final registry mutation: promote the verified candidate.
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        version,
    )

    logger.info(
        "Registered model version %s and updated champion alias",
        version,
    )

    return {
        "status": "registered",
        "model_name": MODEL_NAME,
        "version": version,
        "alias": "champion",
    }



def reject_candidate(candidate: dict, gate: dict) -> dict:
    if not isinstance(gate, dict):
        gate = {}

    logger.warning(
        "Candidate rejected. Candidate AP=%s, champion AP=%s. "
        "The champion alias remains unchanged.",
        gate.get("candidate_average_precision"),
        gate.get("champion_average_precision"),
    )

    client = MlflowClient(
        tracking_uri=experiments.TRACKING_URI
    )
    client.set_tag(
        candidate["run_id"],
        "promotion_status",
        "rejected",
    )

    return {
        "status": "rejected",
        "run_id": candidate["run_id"],
        "quality_gate": gate,
        "champion_changed": False,
    }


def drift_check() -> dict:
    """Run the real feature-drift detector for the latest request batch."""
    from scripts.drift_detection import run_drift_check

    result = run_drift_check()

    logger.info(
        "Drift check result: status=%s, detected=%s, "
        "drifted_features=%s/%s",
        result.get("status"),
        result.get("drift_detected"),
        result.get("drifted_feature_count"),
        result.get("feature_count"),
    )

    return result


def conditional_retrain() -> dict:
    # Phase 6 placeholder. Do not trigger training automatically yet.
    logger.warning(
        "Retraining requested by drift workflow; "
        "automatic retraining is not implemented yet."
    )
    return {
        "status": "not_implemented",
    }
