
from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import average_precision_score


# ---------------------------------------------------------
# PROJECT SETUP
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_experiments as exp
from scripts import drift_detection as drift


OUTPUT_DIR = ROOT / "research" / "gap1_outputs"

SECONDS_PER_DAY = 86400

MIN_DAILY_ROWS = 500
MIN_DAILY_FRAUD = 50

BOOTSTRAP_SEED = 42


# ---------------------------------------------------------
# PSI REFERENCE PROFILE
# Precompute reference quantile bins once per feature.
# This preserves the existing drift_detection PSI formula
# while avoiding repeated quantile calculations.
# ---------------------------------------------------------

def build_reference_profiles(reference, feature_names):

    profiles = {}

    for feature in feature_names:

        series = reference[feature]

        if pd.api.types.is_numeric_dtype(series):

            values = pd.to_numeric(
                series, errors="coerce"
            ).dropna().to_numpy()

            profile = {
                "kind": "numeric",
                "ref_values": values,
            }

            if len(values) == 0:
                profile["empty"] = True

            else:
                edges = np.unique(
                    np.quantile(
                        values,
                        np.linspace(0, 1, 11)
                    )
                )

                if len(edges) < 2:

                    profile["constant_median"] = float(
                        np.median(values)
                    )

                else:

                    edges[0] = -np.inf
                    edges[-1] = np.inf

                    ref_counts = np.histogram(
                        values,
                        bins=edges
                    )[0].astype(float)

                    ref_pct = (
                        ref_counts + 0.5
                    ) / (
                        ref_counts.sum()
                        + 0.5 * len(ref_counts)
                    )

                    profile["edges"] = edges
                    profile["ref_pct"] = ref_pct

            profiles[feature] = profile

        else:

            ref_values = (
                series.astype("string")
                .fillna("__MISSING__")
            )

            top_categories = (
                ref_values.value_counts()
                .head(30)
                .index.tolist()
            )

            allowed = (
                set(top_categories)
                | {"__MISSING__", "__OTHER__"}
            )

            mapped_reference = ref_values.where(
                ref_values.isin(allowed),
                "__OTHER__"
            )

            profiles[feature] = {
                "kind": "categorical",
                "ref_mapped": mapped_reference,
                "allowed": allowed,
            }

    return profiles


# ---------------------------------------------------------
# DAILY FEATURE DRIFT
# ---------------------------------------------------------

def calculate_feature_drift(
    reference_profile,
    current_series,
):

    profile = reference_profile

    if profile["kind"] == "numeric":

        current = pd.to_numeric(
            current_series,
            errors="coerce"
        ).dropna().to_numpy()

        reference = profile["ref_values"]

        if len(reference) == 0 or len(current) == 0:

            psi = 0.0
            ks_statistic = None
            ks_pvalue = None

        elif "constant_median" in profile:

            psi = (
                0.0
                if np.allclose(
                    current,
                    profile["constant_median"]
                )
                else float("inf")
            )

            ks = ks_2samp(reference, current)

            ks_statistic = float(ks.statistic)
            ks_pvalue = float(ks.pvalue)

        else:

            edges = profile["edges"]

            current_counts = np.histogram(
                current,
                bins=edges
            )[0].astype(float)

            current_pct = (
                current_counts + 0.5
            ) / (
                current_counts.sum()
                + 0.5 * len(current_counts)
            )

            reference_pct = profile["ref_pct"]

            psi = float(
                np.sum(
                    (current_pct - reference_pct)
                    * np.log(current_pct / reference_pct)
                )
            )

            ks = ks_2samp(reference, current)

            ks_statistic = float(ks.statistic)
            ks_pvalue = float(ks.pvalue)

    else:

        reference = profile["ref_mapped"]

        current = (
            current_series.astype("string")
            .fillna("__MISSING__")
        )

        current = current.where(
            current.isin(profile["allowed"]),
            "__OTHER__"
        )

        categories = sorted(
            set(reference.unique())
            | set(current.unique())
        )

        ref_counts = (
            reference.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy(float)
        )

        cur_counts = (
            current.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy(float)
        )

        ref_pct = (
            ref_counts + 0.5
        ) / (
            len(reference) + 0.5 * len(categories)
        )

        cur_pct = (
            cur_counts + 0.5
        ) / (
            len(current) + 0.5 * len(categories)
        )

        psi = float(
            np.sum(
                (cur_pct - ref_pct)
                * np.log(cur_pct / ref_pct)
            )
        )

        ks_statistic = None
        ks_pvalue = None

    psi_drifted = (
        not np.isfinite(psi)
        or psi >= drift.PSI_THRESHOLD
    )

    ks_drifted = (
        ks_pvalue is not None
        and ks_pvalue < drift.KS_PVALUE_THRESHOLD
    )

    return {
        "psi": psi,
        "ks_statistic": ks_statistic,
        "ks_pvalue": ks_pvalue,
        "psi_drifted": bool(psi_drifted),
        "ks_drifted": bool(ks_drifted),
        "combined_drifted": bool(
            psi_drifted or ks_drifted
        ),
    }


# ---------------------------------------------------------
# BENJAMINI-HOCHBERG MULTIPLE TEST CORRECTION
# ---------------------------------------------------------

def benjamini_hochberg(pvalues):

    pvalues = np.asarray(pvalues, dtype=float)

    adjusted = np.full(len(pvalues), np.nan)

    valid = np.isfinite(pvalues)

    if not valid.any():
        return adjusted

    values = pvalues[valid]

    order = np.argsort(values)
    sorted_p = values[order]

    n = len(sorted_p)

    ranked = (
        sorted_p * n
        / np.arange(1, n + 1)
    )

    sorted_adjusted = np.minimum.accumulate(
        ranked[::-1]
    )[::-1]

    sorted_adjusted = np.clip(
        sorted_adjusted,
        0,
        1
    )

    restored = np.empty(n)
    restored[order] = sorted_adjusted

    adjusted[valid] = restored

    return adjusted


# ---------------------------------------------------------
# DAILY WINDOW ANALYSIS
# ---------------------------------------------------------

def analyse_split(
    split_name,
    split_df,
    labels,
    model,
    feature_names,
    reference_profiles,
):

    print(f"\nAnalysing {split_name}...")

    timestamps = split_df[
        exp.TIME_COLUMN
    ].to_numpy()

    labels = np.asarray(labels, dtype=int)

    probabilities = model.predict_proba(
        split_df
    )

    classes = list(model.estimator.classes_)

    if 1 not in classes:
        raise ValueError(
            "Fraud class 1 not found in estimator classes."
        )

    fraud_column = classes.index(1)

    fraud_probabilities = probabilities[
        :, fraud_column
    ]

    elapsed = timestamps - timestamps.min()

    day_ids = (
        elapsed // SECONDS_PER_DAY
    ).astype(int)

    complete_day_count = int(
        elapsed.max() // SECONDS_PER_DAY
    )

    complete_mask = (
        day_ids < complete_day_count
    )

    period_ap = average_precision_score(
        labels[complete_mask],
        fraud_probabilities[complete_mask]
    )

    daily_results = []
    feature_results = []
    audit_results = []

    for day_id in range(complete_day_count):

        indices = np.flatnonzero(
            day_ids == day_id
        )

        daily_df = split_df.iloc[indices]
        daily_labels = labels[indices]
        daily_probabilities = fraud_probabilities[indices]

        row_count = len(indices)
        fraud_count = int(daily_labels.sum())

        eligible = (
            row_count >= MIN_DAILY_ROWS
            and fraud_count >= MIN_DAILY_FRAUD
        )

        audit_results.append({
            "split": split_name,
            "day_id": day_id,
            "rows": row_count,
            "fraud_cases": fraud_count,
            "eligible": eligible,
        })

        if not eligible:
            continue

        daily_ap = average_precision_score(
            daily_labels,
            daily_probabilities
        )

        feature_metrics = []

        for feature in feature_names:

            metrics = calculate_feature_drift(
                reference_profiles[feature],
                daily_df[feature]
            )

            feature_metrics.append(metrics)

            feature_results.append({
                "split": split_name,
                "day_id": day_id,
                "feature": feature,
                **metrics,
            })

        psi_count = sum(
            x["psi_drifted"]
            for x in feature_metrics
        )

        ks_count = sum(
            x["ks_drifted"]
            for x in feature_metrics
        )

        combined_count = sum(
            x["combined_drifted"]
            for x in feature_metrics
        )

        finite_psi = [
            x["psi"]
            for x in feature_metrics
            if np.isfinite(x["psi"])
        ]

        ks_statistics = [
            x["ks_statistic"]
            for x in feature_metrics
            if x["ks_statistic"] is not None
        ]

        feature_count = len(feature_names)

        daily_results.append({

            "split": split_name,
            "day_id": day_id,

            "window_start_transactiondt": int(
                timestamps.min()
                + day_id * SECONDS_PER_DAY
            ),

            "window_end_transactiondt": int(
                timestamps.min()
                + (day_id + 1) * SECONDS_PER_DAY
                - 1
            ),

            "observed_min_transactiondt": int(
                timestamps[indices].min()
            ),

            "observed_max_transactiondt": int(
                timestamps[indices].max()
            ),

            "rows": row_count,
            "fraud_cases": fraud_count,

            "fraud_prevalence": float(
                daily_labels.mean()
            ),

            "average_precision": float(daily_ap),

            "period_average_precision": float(
                period_ap
            ),

            "ap_drop_vs_period": float(
                period_ap - daily_ap
            ),

            "psi_drifted_count": int(psi_count),

            "ks_drifted_count": int(ks_count),

            "combined_drifted_count": int(
                combined_count
            ),

            "psi_drift_share": (
                psi_count / feature_count
            ),

            "ks_drift_share": (
                ks_count / feature_count
            ),

            "combined_drift_share": (
                combined_count / feature_count
            ),

            "mean_psi": (
                float(np.mean(finite_psi))
                if finite_psi else np.nan
            ),

            "max_psi": (
                float(np.max(finite_psi))
                if finite_psi else np.nan
            ),

            "mean_ks_statistic": (
                float(np.mean(ks_statistics))
                if ks_statistics else np.nan
            ),

            "feature_count": feature_count,
        })

        print(
            f"  Day {day_id + 1}/{complete_day_count}: "
            f"rows={row_count}, fraud={fraud_count}, "
            f"AP={daily_ap:.4f}, "
            f"combined drift={combined_count}/{feature_count}"
        )

    return (
        daily_results,
        feature_results,
        audit_results,
    )


# ---------------------------------------------------------
# SPEARMAN CORRELATIONS
# ---------------------------------------------------------

def calculate_correlations(daily_df):

    drift_metrics = [
        "psi_drift_share",
        "ks_drift_share",
        "combined_drift_share",
    ]

    outcomes = [
        "ap_drop_vs_period",
        "fraud_prevalence",
    ]

    results = []

    for split_name in daily_df["split"].unique():

        subset = daily_df[
            daily_df["split"] == split_name
        ]

        for metric in drift_metrics:

            for outcome in outcomes:

                x = subset[metric].to_numpy()
                y = subset[outcome].to_numpy()

                if (
                    len(x) < 3
                    or len(np.unique(x)) < 2
                    or len(np.unique(y)) < 2
                ):
                    rho = np.nan
                    pvalue = np.nan

                else:

                    result = spearmanr(x, y)

                    rho = float(result.statistic)
                    pvalue = float(result.pvalue)

                results.append({

                    "split": split_name,
                    "drift_metric": metric,
                    "outcome": outcome,
                    "n_windows": len(subset),
                    "spearman_rho": rho,
                    "p_value": pvalue,

                })

    result_df = pd.DataFrame(results)

    result_df["p_value_bh"] = (
        benjamini_hochberg(
            result_df["p_value"].to_numpy()
        )
    )

    return result_df


# ---------------------------------------------------------
# PLOTS
# ---------------------------------------------------------

def create_plots(daily_df):

    metrics = [
        "psi_drift_share",
        "ks_drift_share",
        "combined_drift_share",
    ]

    for split_name in daily_df["split"].unique():

        subset = daily_df[
            daily_df["split"] == split_name
        ]

        fig, axes = plt.subplots(
            1, 3,
            figsize=(16, 5)
        )

        for ax, metric in zip(axes, metrics):

            ax.scatter(
                subset[metric],
                subset["ap_drop_vs_period"]
            )

            ax.axhline(0, linestyle="--")

            ax.set_xlabel(metric)
            ax.set_ylabel(
                "AP drop vs complete-period AP"
            )

            ax.set_title(
                f"{metric} vs AP drop"
            )

        fig.suptitle(
            f"FraudGuard Gap 1: {split_name}"
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"{split_name}_drift_vs_ap.png",
            dpi=160
        )

        plt.close(fig)


# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------

def write_report(
    daily_df,
    correlations,
    audit_df,
):

    lines = []

    lines.append(
        "FRAUDGUARD GAP 1: DRIFT VS PERFORMANCE"
    )

    lines.append("=" * 55)

    lines.append(
        f"Champion model: {exp.REGISTERED_MODEL_NAME}, version 2"
    )

    lines.append(
        f"Reference: chronological training split"
    )

    lines.append(
        f"PSI threshold: {drift.PSI_THRESHOLD}"
    )

    lines.append(
        f"KS p-value threshold: {drift.KS_PVALUE_THRESHOLD}"
    )

    lines.append(
        f"Minimum daily rows: {MIN_DAILY_ROWS}"
    )

    lines.append(
        f"Minimum daily fraud cases: {MIN_DAILY_FRAUD}"
    )

    lines.append("")

    for split_name in daily_df["split"].unique():

        subset = daily_df[
            daily_df["split"] == split_name
        ]

        audit = audit_df[
            audit_df["split"] == split_name
        ]

        lines.append(f"\n{split_name.upper()}")

        lines.append("-" * 40)

        lines.append(
            f"Complete windows: {len(audit)}"
        )

        lines.append(
            f"Eligible windows: {len(subset)}"
        )

        lines.append(
            f"Excluded windows: "
            f"{len(audit) - len(subset)}"
        )

        lines.append(
            f"Period AP: "
            f"{subset['period_average_precision'].iloc[0]:.6f}"
        )

        lines.append(
            f"Mean daily AP: "
            f"{subset['average_precision'].mean():.6f}"
        )

        lines.append(
            f"Mean PSI drift share: "
            f"{subset['psi_drift_share'].mean():.4f}"
        )

        lines.append(
            f"Mean KS drift share: "
            f"{subset['ks_drift_share'].mean():.4f}"
        )

        lines.append(
            f"Mean combined drift share: "
            f"{subset['combined_drift_share'].mean():.4f}"
        )

    lines.append("\nSPEARMAN CORRELATIONS")

    lines.append("-" * 40)

    for _, row in correlations.iterrows():

        lines.append(
            f"{row['split']} | "
            f"{row['drift_metric']} vs "
            f"{row['outcome']} | "
            f"rho={row['spearman_rho']:.4f} | "
            f"p={row['p_value']:.5f} | "
            f"BH-adjusted p={row['p_value_bh']:.5f}"
        )

    lines.append(
        "\nInterpretation: positive correlation between "
        "drift share and AP drop indicates that greater "
        "drift is associated with lower daily AP."
    )

    lines.append(
        "These are observational associations, not causal "
        "effects. Daily windows are temporally ordered, and "
        "AP is sensitive to fraud prevalence."
    )

    (OUTPUT_DIR / "research_report.txt").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading chronological datasets...")

    mlflow.set_tracking_uri(
        exp.TRACKING_URI
    )

    data = exp.load_splits()

    print("\nLoading frozen champion version 2...")

    model = mlflow.sklearn.load_model(
        f"models:/{exp.REGISTERED_MODEL_NAME}/2"
    )

    classes = list(model.estimator.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Fraud class 1 not found: {classes}"
        )

    feature_names = list(
        data["feature_pipeline"].feature_names
    )

    reference = data["train_df"][
        feature_names
    ]

    print(
        f"Reference rows: {len(reference):,}"
    )

    print(
        f"Selected features: {len(feature_names)}"
    )

    print("\nPreparing reference distributions...")

    profiles = build_reference_profiles(
        reference,
        feature_names
    )

    all_daily = []
    all_features = []
    all_audit = []

    splits = [
        (
            "validation",
            data["valid_df"],
            data["y_valid"]
        ),
        (
            "test",
            data["test_df"],
            data["y_test"]
        ),
    ]

    for split_name, split_df, labels in splits:

        daily, features, audit = analyse_split(
            split_name,
            split_df,
            labels,
            model,
            feature_names,
            profiles,
        )

        all_daily.extend(daily)
        all_features.extend(features)
        all_audit.extend(audit)

    daily_df = pd.DataFrame(all_daily)

    feature_df = pd.DataFrame(all_features)

    audit_df = pd.DataFrame(all_audit)

    if daily_df.empty:
        raise RuntimeError(
            "No eligible daily windows were produced."
        )

    correlations = calculate_correlations(
        daily_df
    )

    daily_df.to_csv(
        OUTPUT_DIR / "daily_metrics.csv",
        index=False
    )

    feature_df.to_csv(
        OUTPUT_DIR / "feature_level_metrics.csv",
        index=False
    )

    audit_df.to_csv(
        OUTPUT_DIR / "window_audit.csv",
        index=False
    )

    correlations.to_csv(
        OUTPUT_DIR / "correlations.csv",
        index=False
    )

    create_plots(daily_df)

    write_report(
        daily_df,
        correlations,
        audit_df,
    )

    print("\n" + "=" * 55)
    print("GAP 1 ANALYSIS COMPLETED")
    print("=" * 55)

    print("\nDaily windows:")
    print(
        daily_df.groupby("split").size()
    )

    print("\nCorrelations:")
    print(
        correlations.to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
