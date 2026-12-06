import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import engineer_features

DEFAULT_REFERENCE_CSV = os.path.join("data", "sl_cars_verified_clean.csv")
DEFAULT_CURRENT_CSV = os.path.join("data", "sl_cars_incoming_batch.csv")
DEFAULT_REPORT_JSON = os.path.join("monitoring", "drift_report.json")

NUMERIC_MONITOR_COLS = [
    "year",
    "vehicle_age",
    "engine_cc",
    "mileage_km",
    "est_excise_floor_log",
    "price_lkr",
]
CATEGORICAL_MONITOR_COLS = ["condition", "fuel", "transmission"]


def compute_psi(expected, actual, bins=10):
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(exp_arr, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / max(len(exp_arr), 1), eps)
    act_pct = np.maximum(act_counts / max(len(act_arr), 1), eps)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_categorical_psi(expected_series, actual_series):
    exp_dist = expected_series.astype(str).value_counts(normalize=True)
    act_dist = actual_series.astype(str).value_counts(normalize=True)
    categories = sorted(set(exp_dist.index) | set(act_dist.index))
    eps = 1e-6
    psi_val = 0.0
    for cat in categories:
        e = max(float(exp_dist.get(cat, 0.0)), eps)
        a = max(float(act_dist.get(cat, 0.0)), eps)
        psi_val += (a - e) * np.log(a / e)
    return float(psi_val)


def evaluate_drift(
    reference_csv=DEFAULT_REFERENCE_CSV,
    current_csv=DEFAULT_CURRENT_CSV,
    psi_threshold=0.20,
    ks_alpha=0.01,
    min_drifted_features=2,
):
    ref_raw = pd.read_csv(reference_csv)
    if os.path.exists(current_csv):
        cur_raw = pd.read_csv(current_csv)
        comparison_mode = "incoming_production_batch"
    else:
        cur_raw = ref_raw.copy()
        comparison_mode = "reference_baseline_self_check"

    ref_df, bm_counts = engineer_features(ref_raw, brand_model_counts=None)
    cur_df, _ = engineer_features(cur_raw, brand_model_counts=bm_counts)

    numeric_metrics = {}
    drifted_features = []

    for col in NUMERIC_MONITOR_COLS:
        psi_val = compute_psi(ref_df[col].values, cur_df[col].values, bins=10)
        ks_stat, ks_p = ks_2samp(
            ref_df[col].dropna().values,
            cur_df[col].dropna().values,
        )
        is_drifted = bool(psi_val >= psi_threshold or (ks_p < ks_alpha and psi_val >= 0.08))
        if is_drifted:
            drifted_features.append(col)
        numeric_metrics[col] = {
            "psi": round(psi_val, 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_p), 6),
            "ref_median": round(float(np.nanmedian(ref_df[col].values)), 2),
            "cur_median": round(float(np.nanmedian(cur_df[col].values)), 2),
            "drifted": is_drifted,
        }

    categorical_metrics = {}
    for col in CATEGORICAL_MONITOR_COLS:
        cat_psi = compute_categorical_psi(ref_df[col], cur_df[col])
        is_drifted = bool(cat_psi >= psi_threshold)
        if is_drifted:
            drifted_features.append(col)
        categorical_metrics[col] = {
            "psi": round(cat_psi, 4),
            "drifted": is_drifted,
        }

    drift_detected = len(drifted_features) >= int(min_drifted_features)
    report = {
        "comparison_mode": comparison_mode,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "psi_threshold": float(psi_threshold),
        "ks_alpha": float(ks_alpha),
        "min_drifted_features": int(min_drifted_features),
        "drifted_feature_count": int(len(drifted_features)),
        "drifted_features": drifted_features,
        "drift_detected": bool(drift_detected),
        "retraining_recommended": bool(drift_detected),
        "numeric_features": numeric_metrics,
        "categorical_features": categorical_metrics,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Sri Lanka Vehicle Auditor Data Drift Detector")
    parser.add_argument("--reference", default=DEFAULT_REFERENCE_CSV)
    parser.add_argument("--current", default=DEFAULT_CURRENT_CSV)
    parser.add_argument("--output", default=DEFAULT_REPORT_JSON)
    parser.add_argument("--psi-threshold", type=float, default=0.20)
    parser.add_argument("--ks-alpha", type=float, default=0.01)
    parser.add_argument("--min-drifted", type=int, default=2)
    parser.add_argument("--fail-on-drift", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    report = evaluate_drift(
        reference_csv=args.reference,
        current_csv=args.current,
        psi_threshold=args.psi_threshold,
        ks_alpha=args.ks_alpha,
        min_drifted_features=args.min_drifted,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as gf:
            gf.write(f"drift_detected={'true' if report['drift_detected'] else 'false'}\n")
            gf.write(f"drifted_count={report['drifted_feature_count']}\n")

    print(
        f"Drift Check Complete ({report['comparison_mode']}) | "
        f"Drifted features: {report['drifted_feature_count']} {report['drifted_features']} | "
        f"Retraining recommended: {report['retraining_recommended']}"
    )
    if args.fail_on_drift and report["drift_detected"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
