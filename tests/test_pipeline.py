import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monitoring.drift_detector import compute_psi, evaluate_drift
from src.features import audit_single_vehicle, engineer_features


def test_verified_dataset_integrity():
    df = pd.read_csv("data/sl_cars_verified_clean.csv")
    assert len(df) >= 8500
    core_cols = [
        "brand",
        "model",
        "year",
        "condition",
        "transmission",
        "body",
        "fuel",
        "engine_cc",
        "mileage_km",
        "location",
        "price_lkr",
    ]
    assert int(df[core_cols].isna().sum().sum()) == 0
    assert df["year"].between(1980, 2026).all()
    assert df["price_lkr"].between(600_000, 250_000_000).all()
    assert df["mileage_km"].between(0, 500_000).all()
    ev_mask = df["fuel"].str.lower() == "electric"
    assert (df.loc[ev_mask, "engine_cc"] == 0).all()
    assert (df.loc[~ev_mask, "engine_cc"].between(550, 6500)).all()


def test_feature_engineering_parity():
    df = pd.read_csv("data/sl_cars_verified_clean.csv").head(50)
    feat_df, counts = engineer_features(df)
    expected_cols = [
        "brand_model",
        "vehicle_age",
        "km_per_year",
        "log_mileage",
        "is_post_ban_import",
        "is_member_int",
        "is_western_metro",
        "excise_cc_bracket",
        "est_excise_floor_log",
        "log_brand_model_freq",
    ]
    for col in expected_cols:
        assert col in feat_df.columns
        assert int(feat_df[col].isna().sum()) == 0
    assert len(counts) > 0


def test_conformal_calibration_and_inference():
    pre = joblib.load("models/preprocessor.pkl")
    ngb = joblib.load("models/ngboost_auditor.pkl")
    ebm = joblib.load("models/ebm_auditor.pkl")
    metadata = json.load(open("models/lookup_metadata.json", encoding="utf-8"))
    metrics = json.load(open("models/metrics_summary.json", encoding="utf-8"))

    assert 78.0 <= metrics["ngboost_calibration"]["calibrated_80pct_coverage"] <= 82.0
    assert metrics["models"]["NGBoost_Probabilistic"]["log_r2"] > metrics["models"]["Ridge_Baseline"]["log_r2"]

    samples = [
        {
            "brand": "Suzuki",
            "model": "Wagon R",
            "year": 2018,
            "condition": "Used",
            "transmission": "Automatic",
            "body": "Hatchback",
            "fuel": "Hybrid",
            "engine_cc": 660,
            "mileage_km": 68000,
            "location": "Colombo",
            "is_member": True,
            "asking_price_lkr": 6_850_000,
        },
        {
            "brand": "BYD",
            "model": "ATTO 3",
            "year": 2025,
            "condition": "Brand New",
            "transmission": "Automatic",
            "body": "SUV / 4x4",
            "fuel": "Electric",
            "engine_cc": 0,
            "mileage_km": 120,
            "location": "Colombo",
            "is_member": True,
            "asking_price_lkr": 16_500_000,
        },
    ]
    for payload in samples:
        res = audit_single_vehicle(payload, pre, ngb, ebm, metadata)
        assert res["band_low_80_lkr"] < res["fair_value_lkr"] < res["band_high_80_lkr"]
        assert res["leasing_floor_15_lkr"] < res["fair_value_lkr"]
        assert res["verdict"] in {
            "Underpriced Deal",
            "Fair Market Price",
            "Moderately High",
            "Overpriced Alert",
        }


def test_drift_detector_baseline_and_shifted(tmp_path):
    report_same = evaluate_drift(
        reference_csv="data/sl_cars_verified_clean.csv",
        current_csv="data/sl_cars_verified_clean.csv",
    )
    assert report_same["drift_detected"] is False
    assert report_same["drifted_feature_count"] == 0

    df = pd.read_csv("data/sl_cars_verified_clean.csv").head(400).copy()
    df["price_lkr"] = df["price_lkr"] * 1.85
    df["mileage_km"] = df["mileage_km"] + 120_000
    shifted_csv = tmp_path / "shifted_batch.csv"
    df.to_csv(shifted_csv, index=False)

    report_shifted = evaluate_drift(
        reference_csv="data/sl_cars_verified_clean.csv",
        current_csv=str(shifted_csv),
    )
    assert report_shifted["drift_detected"] is True
    assert report_shifted["drifted_feature_count"] >= 2
    assert compute_psi(df["year"].values, df["year"].values) == 0.0
