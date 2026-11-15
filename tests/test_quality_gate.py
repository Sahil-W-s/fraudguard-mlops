import numpy as np
import pandas as pd

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts import airflow_pipeline


@pytest.fixture
def candidate():
    return {
        "run_id": "test-candidate-run",
        "model_name": "FraudGuardFraudDetector",
    }


@pytest.fixture
def passing_gate(candidate):
    return {
        "passed": True,
        "candidate_run_id": candidate["run_id"],
        "evaluation_split": "validation",
        "candidate_average_precision": 0.502,
        "champion_average_precision": 0.500,
        "required_average_precision": 0.501,
        "minimum_improvement": 0.001,
        "ap_improvement": 0.002,
        "bootstrap_ci_lower": 0.0005,
        "bootstrap_ci_upper": 0.0035,
        "confidence_level": 0.95,
        "bootstrap_resamples": 1000,
        "practical_improvement_passed": True,
        "statistical_improvement_passed": True,
    }


def test_registration_rejects_ci_crossing_zero(candidate, passing_gate):
    passing_gate["bootstrap_ci_lower"] = -0.0005

    with pytest.raises(ValueError, match="confidence interval"):
        airflow_pipeline.register_candidate(candidate, passing_gate)


def test_registration_rejects_insufficient_ap_improvement(
    candidate, passing_gate
):
    passing_gate["candidate_average_precision"] = 0.5005
    passing_gate["ap_improvement"] = 0.0005

    with pytest.raises(ValueError, match="below threshold"):
        airflow_pipeline.register_candidate(candidate, passing_gate)


def test_registration_rejects_missing_bootstrap_evidence(
    candidate, passing_gate
):
    del passing_gate["bootstrap_ci_lower"]

    with pytest.raises(ValueError, match="invalid gate metrics"):
        airflow_pipeline.register_candidate(candidate, passing_gate)


@patch.object(airflow_pipeline, "configure_mlflow")
@patch.object(airflow_pipeline, "MlflowClient")
@patch.object(airflow_pipeline.mlflow, "register_model")
def test_registration_succeeds_with_valid_gate(
    mock_register,
    mock_client_class,
    mock_configure,
    candidate,
    passing_gate,
):
    mock_client = MagicMock()
    mock_client_class.return_value = mock_client

    mock_client.get_model_version.return_value = SimpleNamespace(
        status="READY"
    )

    mock_register.return_value = SimpleNamespace(version="3")

    result = airflow_pipeline.register_candidate(
        candidate,
        passing_gate,
    )

    assert result["status"] == "registered"
    assert result["version"] == "3"
    assert result["alias"] == "champion"

    mock_register.assert_called_once()
    mock_client.set_registered_model_alias.assert_called_once()
    mock_client.update_model_version.assert_called_once()
    method_calls = [
        call[0] for call in mock_client.method_calls
    ]

    assert method_calls.index("update_model_version") < (
        method_calls.index("set_registered_model_alias")
    )


# Verify metadata is updated before champion promotion.

@patch.object(airflow_pipeline, "configure_mlflow")
@patch.object(airflow_pipeline, "MlflowClient")
@patch.object(airflow_pipeline.mlflow, "register_model")
def test_registration_rejects_non_ready_model(
    mock_register,
    mock_client_class,
    mock_configure,
    candidate,
    passing_gate,
):
    mock_client = MagicMock()
    mock_client_class.return_value = mock_client

    mock_register.return_value = SimpleNamespace(version="4")

    mock_client.get_model_version.return_value = SimpleNamespace(
        status="PENDING_REGISTRATION"
    )

    with pytest.raises(RuntimeError, match="not READY"):
        airflow_pipeline.register_candidate(candidate, passing_gate)

    mock_client.update_model_version.assert_not_called()
    mock_client.set_registered_model_alias.assert_not_called()

@pytest.mark.parametrize(
    ("ci_lower", "expected_pass"),
    [
        (0.0005, True),   # Both statistical and practical checks pass
        (-0.0005, False), # Practical passes, statistical check fails
    ],
)
def test_quality_gate_integration(
    candidate,
    monkeypatch,
    ci_lower,
    expected_pass,
):
    # Arrange: create raw validation data.
    valid_df = pd.DataFrame({
        "TransactionAmt": [100.0, 200.0, 300.0, 400.0],
        "ProductCD": ["W", "C", "R", "W"],
    })

    y_valid = np.array([0, 1, 0, 1])

    monkeypatch.setattr(
        airflow_pipeline,
        "configure_mlflow",
        MagicMock(),
    )

    monkeypatch.setattr(
        airflow_pipeline.experiments,
            "load_cached_validation_data",
        MagicMock(return_value={
            "valid_df": valid_df,
            "y_valid": y_valid,
        }),
    )

    # Mock champion and challenger models.
    champion = MagicMock()
    challenger = MagicMock()

    champion_probabilities = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
        [0.7, 0.3],
        [0.2, 0.8],
    ])

    challenger_probabilities = np.array([
        [0.85, 0.15],
        [0.2, 0.8],
        [0.75, 0.25],
        [0.1, 0.9],
    ])

    champion.predict_proba.return_value = champion_probabilities
    challenger.predict_proba.return_value = challenger_probabilities

    monkeypatch.setattr(
        airflow_pipeline.mlflow.sklearn,
        "load_model",
        MagicMock(side_effect=[champion, challenger]),
    )

    # Mock MLflow client.
    mock_client = MagicMock()

    monkeypatch.setattr(
        airflow_pipeline,
        "MlflowClient",
        MagicMock(return_value=mock_client),
    )

    # Mock paired bootstrap output.
    bootstrap_result = {
        "champion_ap": 0.500,
        "challenger_ap": 0.502,
        "ap_improvement": 0.002,
        "bootstrap_ci_lower": ci_lower,
        "bootstrap_ci_upper": 0.0035,
        "bootstrap_mean_improvement": 0.002,
        "bootstrap_std_improvement": 0.0007,
        "bootstrap_resamples": 1000,
        "confidence_level": 0.95,
        "random_state": 42,
    }

    mock_bootstrap = MagicMock(return_value=bootstrap_result)

    monkeypatch.setattr(
        airflow_pipeline,
        "paired_bootstrap_ap_difference",
        mock_bootstrap,
    )

    # Act.
    result = airflow_pipeline.quality_gate(candidate)

    # Assert: both models receive the original validation dataframe.
    champion.predict_proba.assert_called_once_with(valid_df)
    challenger.predict_proba.assert_called_once_with(valid_df)

    # Assert: correct paired-bootstrap arguments.
    mock_bootstrap.assert_called_once()

    bootstrap_kwargs = mock_bootstrap.call_args.kwargs

    np.testing.assert_array_equal(
        bootstrap_kwargs["y_true"],
        y_valid,
    )

    np.testing.assert_array_equal(
        bootstrap_kwargs["champion_scores"],
        champion_probabilities[:, 1],
    )

    np.testing.assert_array_equal(
        bootstrap_kwargs["challenger_scores"],
        challenger_probabilities[:, 1],
    )

    assert bootstrap_kwargs["n_resamples"] == 1000
    assert bootstrap_kwargs["confidence_level"] == 0.95
    assert bootstrap_kwargs["random_state"] == 42

    # Assert: gate decisions.
    assert result["practical_improvement_passed"] is True
    assert result["statistical_improvement_passed"] == (ci_lower > 0)
    assert result["passed"] is expected_pass

    assert result["ap_improvement"] == 0.002
    assert result["bootstrap_ci_lower"] == ci_lower
    assert result["bootstrap_ci_upper"] == 0.0035

    # Assert: MLflow metrics and tags were recorded.
    assert mock_client.log_metric.call_count == 6
    assert mock_client.set_tag.call_count == 2

    logged_metrics = {
        call.args[1]: call.args[2]
        for call in mock_client.log_metric.call_args_list
    }

    assert logged_metrics["quality_gate_candidate_average_precision"] == 0.502
    assert logged_metrics["quality_gate_champion_average_precision"] == 0.500
    assert logged_metrics["quality_gate_ap_improvement"] == 0.002
    assert logged_metrics["quality_gate_bootstrap_ci_lower"] == ci_lower

    logged_tags = {
        call.args[1]: call.args[2]
        for call in mock_client.set_tag.call_args_list
    }

    assert logged_tags["quality_gate_passed"] == str(expected_pass).lower()
    assert logged_tags["quality_gate_statistically_significant"] == str(
        ci_lower > 0
    ).lower()
