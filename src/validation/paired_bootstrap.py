
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def paired_bootstrap_ap_difference(
    y_true,
    champion_scores,
    challenger_scores,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict:
    """
    Estimate the uncertainty in challenger AP improvement
    using paired bootstrap resampling.

    Both models are evaluated on identical bootstrap samples.

    Difference = challenger AP - champion AP.
    """

    y = np.asarray(y_true)
    champion = np.asarray(champion_scores, dtype=float)
    challenger = np.asarray(challenger_scores, dtype=float)

    if y.ndim != 1:
        raise ValueError("y_true must be one-dimensional")

    if champion.ndim != 1 or challenger.ndim != 1:
        raise ValueError("Prediction arrays must be one-dimensional")

    if not (len(y) == len(champion) == len(challenger)):
        raise ValueError("Input arrays must have equal lengths")

    if len(y) == 0:
        raise ValueError("Input arrays cannot be empty")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("y_true must contain both binary classes: 0 and 1")

    if not np.isfinite(champion).all():
        raise ValueError("Champion predictions contain non-finite values")

    if not np.isfinite(challenger).all():
        raise ValueError("Challenger predictions contain non-finite values")

    if (
        np.any((champion < 0) | (champion > 1))
        or np.any((challenger < 0) | (challenger > 1))
    ):
        raise ValueError("Predicted probabilities must be between 0 and 1")

    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    champion_ap = float(average_precision_score(y, champion))
    challenger_ap = float(average_precision_score(y, challenger))

    point_estimate = challenger_ap - champion_ap

    rng = np.random.default_rng(random_state)
    n = len(y)

    differences = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        indices = rng.integers(0, n, size=n)

        bootstrap_y = y[indices]

        # A bootstrap sample without positives cannot estimate
        # AP meaningfully. Fail rather than silently distort the CI.
        if np.unique(bootstrap_y).size < 2:
            raise RuntimeError(
                "Bootstrap sample contains only one class. "
                "Consider stratified paired resampling."
            )

        bootstrap_champion_ap = average_precision_score(
            bootstrap_y,
            champion[indices],
        )

        bootstrap_challenger_ap = average_precision_score(
            bootstrap_y,
            challenger[indices],
        )

        differences[i] = (
            bootstrap_challenger_ap - bootstrap_champion_ap
        )

    alpha = 1.0 - confidence_level

    ci_lower, ci_upper = np.quantile(
        differences,
        [alpha / 2, 1 - alpha / 2],
    )

    return {
        "champion_ap": champion_ap,
        "challenger_ap": challenger_ap,
        "ap_improvement": float(point_estimate),
        "bootstrap_ci_lower": float(ci_lower),
        "bootstrap_ci_upper": float(ci_upper),
        "bootstrap_mean_improvement": float(np.mean(differences)),
        "bootstrap_std_improvement": float(np.std(differences, ddof=1)),
        "bootstrap_resamples": int(n_resamples),
        "confidence_level": float(confidence_level),
        "random_state": int(random_state),
    }
