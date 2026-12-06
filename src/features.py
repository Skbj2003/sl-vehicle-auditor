import numpy as np
import pandas as pd
from scipy.stats import norm

REFERENCE_YEAR = 2026

NUM_COLS = [
    "year",
    "vehicle_age",
    "engine_cc",
    "mileage_km",
    "log_mileage",
    "km_per_year",
    "is_electric",
    "is_post_ban_import",
    "is_member_int",
    "is_western_metro",
    "est_excise_floor_log",
    "log_brand_model_freq",
]

TE_COLS = ["brand", "brand_model"]

OHE_COLS = [
    "condition",
    "transmission",
    "body",
    "fuel",
    "location",
    "excise_cc_bracket",
]

CAT_COLS = TE_COLS + OHE_COLS
EBM_COLS = NUM_COLS + CAT_COLS

EXCISE_BINS = [-1, 1, 1000, 1300, 1500, 1600, 1800, 2000, 2500, 10000]
EXCISE_LABELS = [
    "EV",
    "<=1000cc",
    "1001-1300cc",
    "1301-1500cc",
    "1501-1600cc",
    "1601-1800cc",
    "1801-2000cc",
    "2001-2500cc",
    ">2500cc",
]

FRIENDLY_TERM_LABELS = {
    "year": "Manufacture Year",
    "vehicle_age": "Vehicle Age",
    "engine_cc": "Engine Capacity (cc)",
    "mileage_km": "Odometer Mileage (km)",
    "log_mileage": "Log Mileage",
    "km_per_year": "Annual Usage Intensity (km/yr)",
    "is_electric": "Electric Powertrain",
    "is_post_ban_import": "Post-Import-Lift Cohort (2023+)",
    "is_member_int": "Verified Dealer Listing",
    "is_western_metro": "Western Province Metro",
    "est_excise_floor_log": "SL Gazette Excise Floor",
    "log_brand_model_freq": "Market Liquidity / Supply",
    "brand": "Manufacturer Brand",
    "brand_model": "Specific Model Identity",
    "condition": "Vehicle Condition",
    "transmission": "Transmission",
    "body": "Body Style",
    "fuel": "Fuel / Powertrain",
    "location": "District Location",
    "excise_cc_bracket": "Excise Tax Slab",
}


def estimate_excise_floor_lkr(row):
    cc = float(row["engine_cc"])
    fuel = str(row["fuel"]).strip().lower()
    if fuel == "electric" or cc <= 0:
        return 2_500_000.0
    if fuel == "hybrid":
        if cc <= 1000:
            return 1_810_900.0
        if cc <= 1300:
            return cc * 2750.0
        if cc <= 1500:
            return cc * 3450.0
        if cc <= 1600:
            return cc * 4800.0
        if cc <= 1800:
            return cc * 6300.0
        if cc <= 2000:
            return cc * 6900.0
        if cc <= 2500:
            return cc * 7250.0
        if cc <= 2750:
            return cc * 8450.0
        if cc <= 3000:
            return cc * 9650.0
        if cc <= 4000:
            return cc * 10850.0
        return cc * 12050.0
    if fuel == "diesel":
        if cc <= 1500:
            return cc * 5550.0
        if cc <= 1600:
            return cc * 6950.0
        if cc <= 1800:
            return cc * 8300.0
        if cc <= 2500:
            return cc * 9650.0
        if cc <= 2750:
            return cc * 10850.0
        if cc <= 3000:
            return cc * 12050.0
        if cc <= 4000:
            return cc * 13300.0
        return cc * 14500.0
    if cc <= 1000:
        return max(1_992_000.0, cc * 2450.0)
    if cc <= 1300:
        return cc * 3850.0
    if cc <= 1500:
        return cc * 4450.0
    if cc <= 1600:
        return cc * 5150.0
    if cc <= 1800:
        return cc * 6400.0
    if cc <= 2000:
        return cc * 7700.0
    if cc <= 2500:
        return cc * 8450.0
    if cc <= 2750:
        return cc * 9650.0
    if cc <= 3000:
        return cc * 10850.0
    if cc <= 4000:
        return cc * 12050.0
    return cc * 13300.0


def engineer_features(df, brand_model_counts=None):
    out = df.copy()
    is_ev = out["fuel"].astype(str).str.strip().str.lower().eq("electric")
    out["is_electric"] = is_ev.astype(int)
    out["engine_cc"] = pd.to_numeric(out["engine_cc"], errors="coerce").fillna(0.0).astype(float)
    out.loc[is_ev, "engine_cc"] = 0.0
    out["mileage_km"] = pd.to_numeric(out["mileage_km"], errors="coerce").fillna(0.0).astype(float)
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype(float)

    out["brand_model"] = out["brand"].astype(str) + "__" + out["model"].astype(str)
    out["vehicle_age"] = np.maximum(REFERENCE_YEAR - out["year"], 0.0)
    out["km_per_year"] = out["mileage_km"] / np.maximum(out["vehicle_age"], 1.0)
    out["log_mileage"] = np.log1p(np.maximum(out["mileage_km"], 0.0))
    out["is_post_ban_import"] = (out["year"] >= 2023).astype(int)
    out["is_member_int"] = out["is_member"].astype(bool).astype(int)
    out["is_western_metro"] = out["location"].isin(["Colombo", "Gampaha", "Kalutara"]).astype(int)
    out["excise_cc_bracket"] = pd.cut(
        out["engine_cc"],
        bins=EXCISE_BINS,
        labels=EXCISE_LABELS,
    ).astype(str)
    out["est_excise_floor_log"] = np.log1p(out.apply(estimate_excise_floor_lkr, axis=1))

    if brand_model_counts is None:
        brand_model_counts = out["brand_model"].value_counts().to_dict()
    out["brand_model_freq"] = out["brand_model"].map(brand_model_counts).fillna(1).astype(float)
    out["log_brand_model_freq"] = np.log1p(out["brand_model_freq"])
    return out, brand_model_counts


def prepare_feature_matrices(df_feat):
    X_tab = df_feat[NUM_COLS + TE_COLS + OHE_COLS].copy()
    X_ebm = df_feat[EBM_COLS].copy()
    for col in CAT_COLS:
        X_tab[col] = X_tab[col].astype(str)
        X_ebm[col] = X_ebm[col].astype(str)
    return X_tab, X_ebm


def format_term_name(term_name):
    if " & " in term_name:
        parts = [FRIENDLY_TERM_LABELS.get(p.strip(), p.strip()) for p in term_name.split("&")]
        return " × ".join(parts)
    return FRIENDLY_TERM_LABELS.get(term_name, term_name)


def classify_deal_verdict(z_score):
    if z_score <= -0.85:
        return "Underpriced Deal"
    if z_score <= 0.65:
        return "Fair Market Price"
    if z_score <= 1.2816:
        return "Moderately High"
    return "Overpriced Alert"


def age_bucket_key(vehicle_age):
    if vehicle_age <= 1:
        return "0_1_yr"
    if vehicle_age <= 4:
        return "2_4_yr"
    if vehicle_age <= 8:
        return "5_8_yr"
    if vehicle_age <= 15:
        return "9_15_yr"
    return "16_plus_yr"


def compute_age_peer_mileage_stats(df_feat):
    temp = df_feat.copy()
    temp["age_bucket"] = temp["vehicle_age"].apply(age_bucket_key)
    stats = {}
    for bucket, grp in temp.groupby("age_bucket"):
        stats[bucket] = {
            "count": int(len(grp)),
            "p10_km_yr": round(float(np.percentile(grp["km_per_year"], 10)), 1),
            "p25_km_yr": round(float(np.percentile(grp["km_per_year"], 25)), 1),
            "median_km_yr": round(float(np.median(grp["km_per_year"])), 1),
            "p75_km_yr": round(float(np.percentile(grp["km_per_year"], 75)), 1),
            "p90_km_yr": round(float(np.percentile(grp["km_per_year"], 90)), 1),
            "median_total_km": round(float(np.median(grp["mileage_km"])), 0),
        }
    stats["overall_median_km_yr"] = round(float(np.median(temp["km_per_year"])), 1)
    return stats


def evaluate_wear_sanity(year, condition, mileage_km, peer_stats):
    age = max(float(REFERENCE_YEAR - int(year)), 0.0)
    km_per_yr = float(mileage_km) / max(age, 1.0)
    bucket = age_bucket_key(age)
    peer = peer_stats.get(
        bucket,
        {
            "p10_km_yr": 2500.0,
            "p25_km_yr": 5500.0,
            "median_km_yr": 9500.0,
            "p75_km_yr": 13500.0,
            "p90_km_yr": 18000.0,
            "median_total_km": 50000.0,
        },
    )
    peer_med = max(float(peer["median_km_yr"]), 1.0)
    ratio = km_per_yr / peer_med

    cond_lower = str(condition).strip().lower()
    if cond_lower == "brand new":
        if mileage_km <= 500:
            return {
                "status": "Normal Delivery Odometer",
                "severity": "good",
                "km_per_year": round(km_per_yr, 0),
                "peer_median_km_yr": round(peer_med, 0),
                "ratio_vs_peers": round(ratio, 2),
                "detail": f"Delivery-grade mileage ({mileage_km:,.0f} km) consistent with Brand New status.",
            }
        return {
            "status": "Condition / Odometer Contradiction",
            "severity": "warn",
            "km_per_year": round(km_per_yr, 0),
            "peer_median_km_yr": round(peer_med, 0),
            "ratio_vs_peers": round(ratio, 2),
            "detail": f"Listed as Brand New with {mileage_km:,.0f} km; verify import auction sheet and registration.",
        }

    if age >= 5 and (mileage_km < 12000 or km_per_yr < max(peer["p10_km_yr"] * 0.65, 1800.0)):
        return {
            "status": "Ultra-Low / Rollback Audit Flag",
            "severity": "warn",
            "km_per_year": round(km_per_yr, 0),
            "peer_median_km_yr": round(peer_med, 0),
            "ratio_vs_peers": round(ratio, 2),
            "detail": (
                f"{km_per_yr:,.0f} km/yr is far below Sri Lankan age-peer median "
                f"({peer_med:,.0f} km/yr); verify emission test certificates & service records."
            ),
        }

    if km_per_yr > max(peer["p90_km_yr"], 20000.0):
        return {
            "status": "High Commercial / Fleet Wear",
            "severity": "high",
            "km_per_year": round(km_per_yr, 0),
            "peer_median_km_yr": round(peer_med, 0),
            "ratio_vs_peers": round(ratio, 2),
            "detail": (
                f"{km_per_yr:,.0f} km/yr exceeds the 90th percentile of Sri Lankan age peers "
                f"({peer['p90_km_yr']:,.0f} km/yr); inspect suspension, hybrid battery, and transmission."
            ),
        }

    if km_per_yr > peer["p75_km_yr"]:
        return {
            "status": "Above-Average Annual Usage",
            "severity": "moderate",
            "km_per_year": round(km_per_yr, 0),
            "peer_median_km_yr": round(peer_med, 0),
            "ratio_vs_peers": round(ratio, 2),
            "detail": (
                f"{km_per_yr:,.0f} km/yr is moderately above Sri Lankan age-peer median "
                f"({peer_med:,.0f} km/yr)."
            ),
        }

    return {
        "status": "Normal Sri Lankan Usage",
        "severity": "good",
        "km_per_year": round(km_per_yr, 0),
        "peer_median_km_yr": round(peer_med, 0),
        "ratio_vs_peers": round(ratio, 2),
        "detail": (
            f"{km_per_yr:,.0f} km/yr aligns closely with Sri Lankan age-peer median "
            f"({peer_med:,.0f} km/yr)."
        ),
    }


def extract_ebm_local_waterfall(ebm_model, X_ebm_one):
    base_log = float(np.ravel(ebm_model.intercept_)[0])
    term_scores = np.asarray(ebm_model.eval_terms(X_ebm_one)[0], dtype=float)
    pred_log = base_log + float(np.sum(term_scores))
    base_lkr = float(np.exp(base_log))
    pred_lkr = float(np.exp(pred_log))

    delta_log = pred_log - base_log
    if abs(delta_log) > 1e-9:
        lkr_per_log_unit = (pred_lkr - base_lkr) / delta_log
    else:
        lkr_per_log_unit = base_lkr

    row_dict = X_ebm_one.iloc[0].to_dict()
    terms = []
    for term_name, score in zip(ebm_model.term_names_, term_scores):
        if " & " in term_name:
            parts = [p.strip() for p in term_name.split("&")]
            val_str = " × ".join(str(row_dict.get(p, "")) for p in parts)
        else:
            raw_v = row_dict.get(term_name, "")
            if isinstance(raw_v, float) and raw_v.is_integer():
                val_str = f"{int(raw_v)}"
            elif isinstance(raw_v, float):
                val_str = f"{raw_v:,.2f}"
            else:
                val_str = str(raw_v)
        terms.append(
            {
                "term": term_name,
                "label": format_term_name(term_name),
                "value": val_str,
                "log_contrib": float(score),
                "pct_effect": float((np.exp(score) - 1.0) * 100.0),
                "lkr_impact": float(score * lkr_per_log_unit),
            }
        )
    terms.sort(key=lambda d: abs(d["lkr_impact"]), reverse=True)
    return {
        "base_log": base_log,
        "base_lkr": base_lkr,
        "ebm_pred_log": pred_log,
        "ebm_pred_lkr": pred_lkr,
        "terms": terms,
    }


def audit_single_vehicle(vehicle_input, preprocessor, ngb_model, ebm_model, metadata):
    row = {
        "brand": str(vehicle_input["brand"]),
        "model": str(vehicle_input["model"]),
        "year": int(vehicle_input["year"]),
        "condition": str(vehicle_input["condition"]),
        "transmission": str(vehicle_input["transmission"]),
        "body": str(vehicle_input["body"]),
        "fuel": str(vehicle_input["fuel"]),
        "engine_cc": float(vehicle_input["engine_cc"]),
        "mileage_km": float(vehicle_input["mileage_km"]),
        "location": str(vehicle_input["location"]),
        "is_member": bool(vehicle_input.get("is_member", False)),
    }
    df_one = pd.DataFrame([row])
    df_feat, _ = engineer_features(df_one, brand_model_counts=metadata["brand_model_counts"])
    X_tab, X_ebm = prepare_feature_matrices(df_feat)

    ebm_log = float(ebm_model.predict(X_ebm)[0])
    X_enc = preprocessor.transform(X_tab)
    dist = ngb_model.pred_dist(X_enc)
    ngb_mu = float(dist.loc[0])
    ngb_raw_sd = float(max(dist.scale[0], 1e-4))

    blend_mu = 0.5 * ebm_log + 0.5 * ngb_mu
    blend_scale_factor = float(
        metadata.get("blend_conformal_scale_factor", metadata["conformal_scale_factor"])
    )
    ngb_scale_factor = float(metadata["conformal_scale_factor"])

    cal_sd = ngb_raw_sd * blend_scale_factor
    ngb_cal_sd = ngb_raw_sd * ngb_scale_factor

    z_80 = float(norm.ppf(0.90))
    z_15 = float(norm.ppf(0.15))

    fair_value_lkr = float(np.exp(blend_mu))
    ebm_fair_lkr = float(np.exp(ebm_log))
    ngb_fair_lkr = float(np.exp(ngb_mu))
    band_low_80_lkr = float(np.exp(blend_mu - z_80 * cal_sd))
    band_high_80_lkr = float(np.exp(blend_mu + z_80 * cal_sd))
    leasing_floor_15_lkr = float(np.exp(blend_mu + z_15 * cal_sd))

    wear_info = evaluate_wear_sanity(
        year=row["year"],
        condition=row["condition"],
        mileage_km=row["mileage_km"],
        peer_stats=metadata.get("age_peer_mileage_stats", {}),
    )
    ebm_local = extract_ebm_local_waterfall(ebm_model, X_ebm)

    result = {
        "input": row,
        "fair_value_lkr": fair_value_lkr,
        "ebm_fair_value_lkr": ebm_fair_lkr,
        "ngb_fair_value_lkr": ngb_fair_lkr,
        "band_low_80_lkr": band_low_80_lkr,
        "band_high_80_lkr": band_high_80_lkr,
        "leasing_floor_15_lkr": leasing_floor_15_lkr,
        "mu_log": blend_mu,
        "ngb_mu_log": ngb_mu,
        "ebm_log": ebm_log,
        "raw_sd_log": ngb_raw_sd,
        "cal_sd_log": cal_sd,
        "ngb_cal_sd_log": ngb_cal_sd,
        "excise_cc_bracket": str(df_feat["excise_cc_bracket"].iloc[0]),
        "est_excise_floor_lkr": float(np.expm1(df_feat["est_excise_floor_log"].iloc[0])),
        "wear_sanity": wear_info,
        "ebm_local": ebm_local,
    }

    asking = vehicle_input.get("asking_price_lkr")
    if asking is not None and float(asking) > 0:
        asking_f = float(asking)
        z_score = float((np.log(asking_f) - blend_mu) / cal_sd)
        percentile = float(norm.cdf(z_score) * 100.0)
        variance_lkr = asking_f - fair_value_lkr
        variance_pct = (asking_f / fair_value_lkr - 1.0) * 100.0
        result.update(
            {
                "asking_price_lkr": asking_f,
                "variance_lkr": variance_lkr,
                "variance_pct": variance_pct,
                "z_score": z_score,
                "market_percentile": percentile,
                "verdict": classify_deal_verdict(z_score),
            }
        )

    return result
