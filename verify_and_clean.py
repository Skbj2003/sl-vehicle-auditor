import json
import os
import re
import numpy as np
import pandas as pd

INPUT_CSV = "data/sl_vehicles_raw_10k_dec2026.csv"
CLEAN_CSV = "data/sl_cars_verified_clean.csv"
QUARANTINE_CSV = "data/sl_cars_quarantined_audit.csv"
REPORT_JSON = "data/data_quality_report.json"

os.makedirs("data", exist_ok=True)

NON_CAR_REGEX = re.compile(
    r"\b(?:elf|lorry|truck|freezer|tipper|bus|tractor|three\s*wheel|tuk|excavator|crew\s*cab|qute)\b",
    re.IGNORECASE,
)


def parse_numeric(series):
    return (
        series.astype(str)
        .str.replace(r"[^\d]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )


def verify_and_clean(input_csv=INPUT_CSV):
    raw = pd.read_csv(input_csv, low_memory=False)
    total_raw = len(raw)
    df = raw.copy()

    df.columns = [
        c.strip().lower().replace(" / ", "_").replace("/", "_").replace(" ", "_")
        for c in df.columns
    ]
    if "trim__edition" in df.columns:
        df = df.rename(columns={"trim__edition": "trim_edition"})

    df["price_lkr"] = pd.to_numeric(df["price_lkr"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["engine_cc"] = parse_numeric(df["engine"])
    df["mileage_km"] = parse_numeric(df["mileage"])
    df["posted_dt"] = pd.to_datetime(df["posted_date"], errors="coerce", utc=True)

    mojibake_body_count = 0
    if "body" in df.columns:
        mojibake_body_count = int(
            df["body"].isin(["CoupÃ©/Sports", "Coupé/Sports"]).sum()
        )
        df["body"] = df["body"].replace(
            {"CoupÃ©/Sports": "Coupe/Sports", "Coupé/Sports": "Coupe/Sports"}
        )

    for text_col in ["title", "trim_edition"]:
        if text_col in df.columns:
            df[text_col] = (
                df[text_col]
                .replace({"CoupÃ©": "Coupe", "Coupé": "Coupe", "Ã\x97": "x"}, regex=True)
            )

    quarantine_frames = []

    def drop_with_reason(frame, mask, reason):
        aligned_mask = (
            mask.reindex(frame.index, fill_value=False)
            if isinstance(mask, pd.Series)
            else pd.Series(mask, index=frame.index, dtype=bool)
        )
        bad = frame[aligned_mask].copy()
        if not bad.empty:
            bad["audit_reason"] = reason
            quarantine_frames.append(bad)
        return frame[~aligned_mask].copy()

    if "vehicle_category" in df.columns:
        df = drop_with_reason(
            df,
            df["vehicle_category"].astype(str).str.lower() != "cars",
            "EXCLUDED_VANS_INCOMPLETE_SCHEMA",
        )

    raw_cars = len(df)

    df = drop_with_reason(
        df,
        df["price_lkr"].isna()
        | df["year"].isna()
        | df["brand"].isna()
        | df["model"].isna()
        | df["condition"].isna()
        | df["fuel"].isna()
        | df["transmission"].isna()
        | df["location"].isna()
        | df["is_member"].isna(),
        "MISSING_CORE_FIELDS",
    )
    df = drop_with_reason(
        df,
        (df["year"] < 1980) | (df["year"] > 2026),
        "OUT_OF_RANGE_YEAR_VINTAGE_OR_PREORDER",
    )
    df = drop_with_reason(
        df,
        (df["price_lkr"] < 600_000) | (df["price_lkr"] > 250_000_000),
        "OUT_OF_MARKET_PRICE_BOUNDS_OR_EXOTIC",
    )
    df = drop_with_reason(
        df,
        df["mileage_km"].isna() | (df["mileage_km"] < 0) | (df["mileage_km"] > 500_000),
        "IMPOSSIBLE_MILEAGE",
    )
    df = drop_with_reason(
        df,
        df["title"].astype(str).str.contains(NON_CAR_REGEX, na=False),
        "NON_PASSENGER_COMMERCIAL_OR_QUADRICYCLE",
    )

    is_ev = df["fuel"].astype(str).str.lower().eq("electric")
    df = drop_with_reason(
        df,
        (df["year"] >= 2022) & (~is_ev) & (df["price_lkr"] < 4_500_000),
        "POST_2022_BELOW_IMPORT_TAX_FLOOR",
    )
    is_ev = df["fuel"].astype(str).str.lower().eq("electric")
    df = drop_with_reason(
        df,
        (df["year"] >= 2022) & is_ev & (df["price_lkr"] < 3_500_000),
        "POST_2022_EV_BELOW_TAX_FLOOR",
    )

    is_ev = df["fuel"].astype(str).str.lower().eq("electric")
    df["is_electric"] = is_ev.astype(int)
    df.loc[is_ev, "engine_cc"] = 0.0

    df = drop_with_reason(
        df,
        (~is_ev)
        & (df["engine_cc"].isna() | (df["engine_cc"] < 550) | (df["engine_cc"] > 6500)),
        "IMPOSSIBLE_ICE_ENGINE_CC",
    )

    df["condition_original"] = df["condition"]
    bn_mask = df["condition"].astype(str).str.lower().eq("brand new")
    reclass_used = bn_mask & ((df["year"] <= 2021) | (df["mileage_km"] > 20_000))
    reclass_recond = (
        bn_mask & (~reclass_used) & ((df["year"] <= 2024) & (df["mileage_km"] > 2_000))
    )
    df.loc[reclass_used, "condition"] = "Used"
    df.loc[reclass_recond, "condition"] = "Reconditioned"
    df["condition_repaired"] = (reclass_used | reclass_recond).astype(int)

    imp_mask = df["condition"].astype(str).str.lower().eq("import")
    import_mapped_count = int(imp_mask.sum())
    df.loc[imp_mask & (df["mileage_km"] <= 500), "condition"] = "Brand New"
    df.loc[imp_mask & (df["mileage_km"] > 500), "condition"] = "Reconditioned"

    body_mode = (
        df.dropna(subset=["body"])
        .groupby(["brand", "model"])["body"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    missing_body_before = int(df["body"].isna().sum())
    df["body"] = df.apply(
        lambda r: body_mode.get((r["brand"], r["model"]), "Unknown")
        if pd.isna(r["body"])
        else r["body"],
        axis=1,
    )
    missing_body_repaired = missing_body_before - int((df["body"] == "Unknown").sum())

    df = df.sort_values("posted_dt", ascending=False)
    dup_subset = [
        "brand",
        "model",
        "year",
        "mileage_km",
        "engine_cc",
        "price_lkr",
        "location",
    ]
    df = drop_with_reason(
        df,
        df.duplicated(subset=dup_subset, keep="first"),
        "DUPLICATE_VEHICLE_LISTING",
    )

    df["year_bucket"] = (df["year"] // 3) * 3
    outlier_idx = []
    for _, grp in df.groupby(["brand", "model", "condition", "fuel", "year_bucket"]):
        if len(grp) >= 5:
            med = grp["price_lkr"].median()
            ratio = grp["price_lkr"] / med
            bad_ids = grp[(ratio < 0.45) | (ratio > 2.5)].index.tolist()
            outlier_idx.extend(bad_ids)

    df = drop_with_reason(
        df,
        df.index.isin(outlier_idx),
        "EXTREME_COHORT_PRICE_TYPO",
    )

    df = df.drop(columns=["year_bucket", "posted_dt"], errors="ignore").reset_index(
        drop=True
    )
    df.to_csv(CLEAN_CSV, index=False)

    quarantined = (
        pd.concat(quarantine_frames, ignore_index=True)
        if quarantine_frames
        else pd.DataFrame()
    )
    quarantined.to_csv(QUARANTINE_CSV, index=False)

    spot_n = min(15, len(df))
    spot_check = (
        df.sample(n=spot_n, random_state=42)[
            ["title", "price_lkr", "year", "condition", "mileage_km", "engine_cc", "url"]
        ].to_dict(orient="records")
    )
    reason_counts = (
        quarantined["audit_reason"].value_counts().to_dict()
        if not quarantined.empty
        else {}
    )

    report = {
        "input_file": input_csv,
        "total_raw_rows": int(total_raw),
        "raw_passenger_cars": int(raw_cars),
        "verified_clean_rows": int(len(df)),
        "quarantined_rows": int(len(quarantined)),
        "car_retention_rate_pct": round(100.0 * len(df) / max(raw_cars, 1), 2),
        "quarantine_breakdown": reason_counts,
        "deterministic_repairs": {
            "ev_engine_cc_normalized": int(df["is_electric"].sum()),
            "brand_new_condition_repaired": int(df["condition_repaired"].sum()),
            "import_condition_mapped": import_mapped_count,
            "missing_body_imputed_by_model": int(missing_body_repaired),
            "mojibake_body_normalized": mojibake_body_count,
        },
        "verified_numeric_bounds": {
            "price_lkr_min": int(df["price_lkr"].min()),
            "price_lkr_median": int(df["price_lkr"].median()),
            "price_lkr_max": int(df["price_lkr"].max()),
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
            "mileage_km_median": float(df["mileage_km"].median()),
        },
        "manual_spot_check_urls": spot_check,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== DATA VERIFICATION COMPLETE ===")
    print(f"Raw rows        : {total_raw:,} (Passenger cars: {raw_cars:,})")
    print(f"Verified clean  : {len(df):,} ({report['car_retention_rate_pct']}% of cars)")
    print(f"Quarantined     : {len(quarantined):,}")
    print("Quarantine breakdown:", reason_counts)
    print("Deterministic repairs:", report["deterministic_repairs"])
    print(f"Saved -> {CLEAN_CSV}, {QUARANTINE_CSV}, {REPORT_JSON}")


if __name__ == "__main__":
    verify_and_clean()