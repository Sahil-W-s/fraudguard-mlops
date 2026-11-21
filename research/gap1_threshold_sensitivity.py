
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "research" / "gap1_outputs"

THRESHOLDS = [
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
]

DRIFT_METRICS = [
    "psi_share",
    "ks_raw_share",
    "ks_bh_share",
    "combined_raw_share",
    "combined_bh_share",
]

OUTCOMES = [
    "average_precision",
    "ap_drop_vs_period",
    "fraud_prevalence",
]


def summarize_group(group):

    if group.empty:
        return {
            "days": 0,
            "mean_ap": np.nan,
            "mean_ap_drop": np.nan,
            "mean_fraud_prevalence": np.nan,
        }

    return {
        "days": len(group),

        "mean_ap": group[
            "average_precision"
        ].mean(),

        "mean_ap_drop": group[
            "ap_drop_vs_period"
        ].mean(),

        "mean_fraud_prevalence": group[
            "fraud_prevalence"
        ].mean(),
    }


def main():

    daily_path = OUTPUT_DIR / "daily_metrics.csv"
    drift_path = OUTPUT_DIR / "daily_drift_shares_corrected.csv"

    if not daily_path.exists() or not drift_path.exists():
        raise FileNotFoundError(
            "Required Gap 1 output files are missing."
        )

    daily = pd.read_csv(daily_path)
    drift = pd.read_csv(drift_path)

    data = daily.merge(
        drift,
        on=["split", "day_id"],
        validate="one_to_one",
    )

    results = []

    for split_name, split_data in data.groupby("split"):

        for metric in DRIFT_METRICS:

            for threshold in THRESHOLDS:

                alert_mask = (
                    split_data[metric] >= threshold
                )

                alert_days = split_data[alert_mask]
                non_alert_days = split_data[~alert_mask]

                alert_summary = summarize_group(
                    alert_days
                )

                non_alert_summary = summarize_group(
                    non_alert_days
                )

                results.append({

                    "split": split_name,
                    "drift_metric": metric,
                    "threshold": threshold,

                    "total_days": len(split_data),

                    "alert_days": len(alert_days),

                    "non_alert_days": len(non_alert_days),

                    "alert_rate": (
                        len(alert_days) / len(split_data)
                    ),

                    "alert_mean_ap": (
                        alert_summary["mean_ap"]
                    ),

                    "non_alert_mean_ap": (
                        non_alert_summary["mean_ap"]
                    ),

                    "alert_mean_ap_drop": (
                        alert_summary["mean_ap_drop"]
                    ),

                    "non_alert_mean_ap_drop": (
                        non_alert_summary["mean_ap_drop"]
                    ),

                    "alert_mean_fraud_prevalence": (
                        alert_summary["mean_fraud_prevalence"]
                    ),

                    "non_alert_mean_fraud_prevalence": (
                        non_alert_summary["mean_fraud_prevalence"]
                    ),

                    "alert_days_mean_ap_minus_non_alert": (
                        alert_summary["mean_ap"]
                        - non_alert_summary["mean_ap"]
                        if (
                            alert_summary["days"] > 0
                            and non_alert_summary["days"] > 0
                        )
                        else np.nan
                    ),

                    "alert_days_mean_ap_drop_minus_non_alert": (
                        alert_summary["mean_ap_drop"]
                        - non_alert_summary["mean_ap_drop"]
                        if (
                            alert_summary["days"] > 0
                            and non_alert_summary["days"] > 0
                        )
                        else np.nan
                    ),

                })

    result_df = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR / "threshold_sensitivity.csv"
    )

    result_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("FRAUDGUARD GAP 1: THRESHOLD SENSITIVITY")
    print("=" * 75)

    for split_name in result_df["split"].unique():

        print(f"\n{'=' * 75}")
        print(split_name.upper())
        print("=" * 75)

        subset = result_df[
            result_df["split"] == split_name
        ]

        for metric in DRIFT_METRICS:

            metric_data = subset[
                subset["drift_metric"] == metric
            ]

            print(f"\n--- {metric} ---")

            columns = [
                "threshold",
                "alert_days",
                "non_alert_days",
                "alert_rate",
                "alert_mean_ap",
                "non_alert_mean_ap",
                "alert_mean_ap_drop",
                "non_alert_mean_ap_drop",
            ]

            print(
                metric_data[columns]
                .round(4)
                .to_string(index=False)
            )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
