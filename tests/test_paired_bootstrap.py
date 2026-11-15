
import numpy as np
import pytest

from src.validation.paired_bootstrap import (
    paired_bootstrap_ap_difference,
)


@pytest.fixture
def sample_predictions():
    rng = np.random.default_rng(123)

    y = np.array([0] * 900 + [1] * 100)

    champion = np.where(
        y == 1,
        rng.uniform(0.45, 0.85, len(y)),
        rng.uniform(0.05, 0.65, len(y)),
    )

    challenger = np.where(
        y == 1,
        rng.uniform(0.75, 0.99, len(y)),
        rng.uniform(0.01, 0.35, len(y)),
    )

    return y, champion, challenger


def test_bootstrap_is_reproducible(sample_predictions):
    y, champion, challenger = sample_predictions

    first = paired_bootstrap_ap_difference(
        y, champion, challenger,
        n_resamples=200,
        random_state=42,
    )

    second = paired_bootstrap_ap_difference(
        y, champion, challenger,
        n_resamples=200,
        random_state=42,
    )

    assert first == second


def test_clear_improvement_has_positive_confidence_interval(
    sample_predictions,
):
    y, champion, challenger = sample_predictions

    result = paired_bootstrap_ap_difference(
        y, champion, challenger,
        n_resamples=500,
        random_state=42,
    )

    assert result["ap_improvement"] > 0
    assert result["bootstrap_ci_lower"] > 0
    assert (
        result["bootstrap_ci_lower"]
        <= result["bootstrap_ci_upper"]
    )


def test_identical_predictions_have_zero_improvement():
    rng = np.random.default_rng(10)

    y = np.array([0] * 900 + [1] * 100)
    predictions = rng.uniform(0, 1, len(y))

    result = paired_bootstrap_ap_difference(
        y,
        predictions,
        predictions,
        n_resamples=200,
        random_state=42,
    )

    assert result["ap_improvement"] == 0
    assert result["bootstrap_ci_lower"] == 0
    assert result["bootstrap_ci_upper"] == 0


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap_ap_difference(
            [0, 1, 0],
            [0.1, 0.9],
            [0.2, 0.8],
        )


def test_rejects_invalid_resample_count():
    with pytest.raises(ValueError, match="at least 100"):
        paired_bootstrap_ap_difference(
            [0, 1],
            [0.1, 0.9],
            [0.2, 0.8],
            n_resamples=10,
        )
