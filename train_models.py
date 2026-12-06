import json
import os
import warnings

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingRegressor
from ngboost import NGBRegressor
from ngboost.distns import Normal
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

from src.features import (
    NUM_COLS,
    OHE_COLS,
    TE_COLS,
    audit_single_vehicle,
    classify_deal_verdict,
    compute_age_peer_mileage_stats,
    engineer_features,
    format_term_name,
    prepare_feature_matrices,
)

warnings.filterwarnings("ignore")

CLEAN_CSV = "data/sl_cars_verified_clean.csv"
MODELS_DIR = "models"
FIGURES_DIR = os.path.join("reports", "figures")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

EBM_INTERACTION_PAIRS = [
    ("vehicle_age", "condition"),
    ("vehicle_age", "fuel"),
    ("engine_cc", "fuel"),
    ("engine_cc", "vehicle_age"),
    ("mileage_km", "vehicle_age"),
    ("condition", "mileage_km"),
    ("est_excise_floor_log", "vehicle_age"),
    ("body", "engine_cc"),
]


def make_preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS),
            (
                "te",
                TargetEncoder(target_type="continuous", smooth="auto", random_state=42),
                TE_COLS,
            ),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                OHE_COLS,
            ),
        ]
    )


def evaluate_predictions(y_true_lkr, y_true_log, pred_log):
    pred_lkr = np.exp(pred_log)
    ape = np.abs(y_true_lkr - pred_lkr) / y_true_lkr
    return {
        "log_r2": round(float(r2_score(y_true_log, pred_log)), 4),
        "log_rmse": round(float(root_mean_squared_error(y_true_log, pred_log)), 4),
        "mae_lkr": round(float(mean_absolute_error(y_true_lkr, pred_lkr)), 0),
        "rmse_lkr": round(float(root_mean_squared_error(y_true_lkr, pred_lkr)), 0),
        "mape_pct": round(float(np.mean(ape) * 100.0), 2),
        "median_ape_pct": round(float(np.median(ape) * 100.0), 2),
    }


def extract_ebm_shape(global_exp, term_idx):
    data = global_exp.data(term_idx)
    names = list(data["names"])
    scores = np.asarray(data["scores"], dtype=float)
    upper = np.asarray(data.get("upper_bounds", scores), dtype=float)
    lower = np.asarray(data.get("lower_bounds", scores), dtype=float)
    if len(names) == len(scores) + 1:
        edges = np.asarray(names, dtype=float)
        x_vals = 0.5 * (edges[:-1] + edges[1:])
    else:
        x_vals = names
    return x_vals, scores, lower, upper


def save_publication_figures(
    metrics,
    y_lkr,
    y_log,
    oof_ngb_mu,
    oof_ngb_sd,
    scale_cal_factor,
    oof_export,
    final_ebm,
):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    model_keys = [
        "Ridge_Baseline",
        "DecisionTree_Baseline",
        "NGBoost_Probabilistic",
        "EBM_Glassbox",
        "EBM_NGBoost_Blend",
    ]
    display_labels = [
        "Ridge\nRegression",
        "Decision\nTree",
        "NGBoost\n(Normal)",
        "EBM\nGlassbox",
        "50/50 EBM +\nNGBoost Blend",
    ]
    colors = ["#94a3b8", "#64748b", "#2563eb", "#0d9488", "#0f172a"]

    mapes = [metrics["models"][k]["mape_pct"] for k in model_keys]
    med_apes = [metrics["models"][k]["median_ape_pct"] for k in model_keys]
    log_r2s = [metrics["models"][k]["log_r2"] for k in model_keys]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    x = np.arange(len(model_keys))
    w = 0.36
    bars1 = axes[0].bar(x - w / 2, mapes, width=w, color=colors, edgecolor="none", label="Mean APE (MAPE %)")
    bars2 = axes[0].bar(
        x + w / 2,
        med_apes,
        width=w,
        color=colors,
        alpha=0.55,
        edgecolor="#1e293b",
        linewidth=0.8,
        label="Median APE (%)",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(display_labels)
    axes[0].set_ylabel("Percentage Valuation Error (%) — Lower is Better")
    axes[0].set_title("A. 5-Fold Out-of-Fold Valuation Error (MAPE & MedAPE)")
    axes[0].grid(axis="y")
    axes[0].legend(frameon=True, facecolor="white", loc="upper right")
    axes[0].set_ylim(0, max(mapes) * 1.2)
    for b in bars1:
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.4,
            f"{b.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    for b in bars2:
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.4,
            f"{b.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    bars_r2 = axes[1].bar(x, log_r2s, width=0.52, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(display_labels)
    axes[1].set_ylabel("Out-of-Fold Log-Price R² — Higher is Better")
    axes[1].set_title("B. 5-Fold Cross-Validation Explained Variance (Log R²)")
    axes[1].grid(axis="y")
    min_r2 = max(0.0, min(log_r2s) - 0.08)
    axes[1].set_ylim(min_r2, 1.01)
    for b in bars_r2:
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.006,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "Sri Lanka Vehicle Fair-Value Benchmark (n = 9,023 Verified Passenger Cars, 5-Fold CV)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_model_cv_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    cal_curve = metrics["ngboost_calibration"]["reliability_curve"]
    nom = [pt["nominal_pct"] for pt in cal_curve]
    raw_emp = [pt["raw_empirical_pct"] for pt in cal_curve]
    cal_emp = [pt["calibrated_empirical_pct"] for pt in cal_curve]

    axes[0].plot([0, 100], [0, 100], "--", color="#64748b", linewidth=1.3, label="Ideal Calibration (y = x)")
    axes[0].plot(nom, raw_emp, "o-", color="#ef4444", linewidth=2, label="Uncalibrated NGBoost")
    axes[0].plot(nom, cal_emp, "s-", color="#0d9488", linewidth=2.2, label="Conformal-Calibrated NGBoost")
    axes[0].scatter(
        [80],
        [metrics["ngboost_calibration"]["calibrated_80pct_coverage"]],
        s=90,
        color="#0f172a",
        zorder=5,
        label=f"80% Band Empirical: {metrics['ngboost_calibration']['calibrated_80pct_coverage']:.1f}%",
    )
    axes[0].set_xlim(5, 98)
    axes[0].set_ylim(5, 98)
    axes[0].set_xlabel("Nominal Prediction Interval Coverage (%)")
    axes[0].set_ylabel("Empirical Out-of-Fold Coverage (%)")
    axes[0].set_title("A. Probabilistic Interval Calibration Curve")
    axes[0].grid(True)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white")

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(y_lkr), size=min(1400, len(y_lkr)), replace=False)
    order = np.argsort(oof_ngb_mu[sample_idx])
    s_idx = sample_idx[order]

    pred_m = np.exp(oof_ngb_mu[s_idx]) / 1e6
    act_m = y_lkr[s_idx] / 1e6
    z80 = norm.ppf(0.90)
    cal_sd_s = oof_ngb_sd[s_idx] * scale_cal_factor
    low_m = np.exp(oof_ngb_mu[s_idx] - z80 * cal_sd_s) / 1e6
    high_m = np.exp(oof_ngb_mu[s_idx] + z80 * cal_sd_s) / 1e6
    in_band = (act_m >= low_m) & (act_m <= high_m)

    axes[1].fill_between(
        pred_m,
        low_m,
        high_m,
        color="#99f6e4",
        alpha=0.38,
        label="Calibrated 80% Fair-Value Band",
    )
    axes[1].scatter(
        pred_m[in_band],
        act_m[in_band],
        s=11,
        alpha=0.55,
        color="#0f766e",
        label="Inside 80% Band",
    )
    axes[1].scatter(
        pred_m[~in_band],
        act_m[~in_band],
        s=13,
        alpha=0.65,
        color="#e11d48",
        label="Outside 80% Band (Deals / Overpriced)",
    )
    lims = [min(pred_m.min(), act_m.min()), max(pred_m.max(), act_m.max())]
    axes[1].plot(lims, lims, "--", color="#0f172a", linewidth=1.4, label="Fair Value Parity")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Predicted Fair Market Value (LKR Millions, Log Scale)")
    axes[1].set_ylabel("Observed Seller Asking Price (LKR Millions, Log Scale)")
    axes[1].set_title("B. Out-of-Fold Predicted vs. Actual Prices with 80% Band")
    axes[1].grid(True, which="both")
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle(
        "NGBoost Heteroscedastic Uncertainty & Split-Conformal Calibration",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURES_DIR, "fig2_ngboost_calibration_scatter.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    global_exp = final_ebm.explain_global()
    overall = global_exp.data()
    term_names = list(overall["names"])
    term_scores = np.asarray(overall["scores"], dtype=float)
    top_idx = np.argsort(term_scores)[-12:]

    fig = plt.figure(figsize=(15.5, 9.5), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], hspace=0.34, wspace=0.40)

    ax_imp = fig.add_subplot(gs[:, 0])
    imp_labels = [format_term_name(term_names[i]) for i in top_idx]
    imp_vals = term_scores[top_idx]
    ax_imp.barh(np.arange(len(top_idx)), imp_vals, color="#0f766e", height=0.68)
    ax_imp.set_yticks(np.arange(len(top_idx)))
    ax_imp.set_yticklabels(imp_labels, fontsize=9)
    ax_imp.set_xlabel("Mean Absolute Log-Price Contribution")
    ax_imp.set_title("A. Top 12 EBM Global Feature Importances")
    ax_imp.grid(axis="x")

    name_to_idx = {n: i for i, n in enumerate(term_names)}

    ax_age = fig.add_subplot(gs[0, 1])
    x_age, s_age, l_age, u_age = extract_ebm_shape(global_exp, name_to_idx["vehicle_age"])
    mask_age = np.asarray(x_age) <= 35
    ax_age.plot(np.asarray(x_age)[mask_age], (np.exp(s_age[mask_age]) - 1) * 100, color="#1d4ed8", lw=2.2)
    ax_age.fill_between(
        np.asarray(x_age)[mask_age],
        (np.exp(l_age[mask_age]) - 1) * 100,
        (np.exp(u_age[mask_age]) - 1) * 100,
        color="#93c5fd",
        alpha=0.35,
    )
    ax_age.axhline(0, color="#64748b", lw=1, ls="--")
    ax_age.set_xlabel("Vehicle Age (Years since Manufacture)")
    ax_age.set_ylabel("Additive Price Effect (%)")
    ax_age.set_title("B. Vehicle Age Depreciation Curve")
    ax_age.grid(True)

    ax_mil = fig.add_subplot(gs[0, 2])
    x_mil, s_mil, l_mil, u_mil = extract_ebm_shape(global_exp, name_to_idx["mileage_km"])
    x_mil_k = np.asarray(x_mil, dtype=float) / 1000.0
    mask_mil = x_mil_k <= 300
    ax_mil.plot(x_mil_k[mask_mil], (np.exp(s_mil[mask_mil]) - 1) * 100, color="#0d9488", lw=2.2)
    ax_mil.fill_between(
        x_mil_k[mask_mil],
        (np.exp(l_mil[mask_mil]) - 1) * 100,
        (np.exp(u_mil[mask_mil]) - 1) * 100,
        color="#99f6e4",
        alpha=0.35,
    )
    ax_mil.axhline(0, color="#64748b", lw=1, ls="--")
    ax_mil.set_xlabel("Odometer Mileage (Thousands of km)")
    ax_mil.set_ylabel("Additive Price Effect (%)")
    ax_mil.set_title("C. Odometer Mileage Decay")
    ax_mil.grid(True)

    ax_cc = fig.add_subplot(gs[1, 1])
    x_cc, s_cc, l_cc, u_cc = extract_ebm_shape(global_exp, name_to_idx["engine_cc"])
    x_cc_arr = np.asarray(x_cc, dtype=float)
    mask_cc = (x_cc_arr >= 550) & (x_cc_arr <= 3500)
    ax_cc.plot(x_cc_arr[mask_cc], (np.exp(s_cc[mask_cc]) - 1) * 100, color="#7c3aed", lw=2.2)
    ax_cc.fill_between(
        x_cc_arr[mask_cc],
        (np.exp(l_cc[mask_cc]) - 1) * 100,
        (np.exp(u_cc[mask_cc]) - 1) * 100,
        color="#ddd6fe",
        alpha=0.38,
    )
    for slab in [1000, 1500, 2000]:
        ax_cc.axvline(slab, color="#ef4444", lw=0.9, ls=":")
    ax_cc.axhline(0, color="#64748b", lw=1, ls="--")
    ax_cc.set_xlabel("Engine Displacement (cc) [Red = Excise Cliffs]")
    ax_cc.set_ylabel("Additive Price Effect (%)")
    ax_cc.set_title("D. Engine Capacity & SL Excise Cliffs")
    ax_cc.grid(True)

    ax_cf = fig.add_subplot(gs[1, 2])
    x_cond, s_cond, _, _ = extract_ebm_shape(global_exp, name_to_idx["condition"])
    x_fuel, s_fuel, _, _ = extract_ebm_shape(global_exp, name_to_idx["fuel"])
    cat_labels = [f"Cond: {c}" for c in x_cond] + [f"Fuel: {f}" for f in x_fuel]
    cat_pct = list((np.exp(s_cond) - 1) * 100) + list((np.exp(s_fuel) - 1) * 100)
    bar_cols = ["#059669" if v >= 0 else "#e11d48" for v in cat_pct]
    y_pos = np.arange(len(cat_labels))
    ax_cf.barh(y_pos, cat_pct, color=bar_cols, height=0.62)
    ax_cf.axvline(0, color="#334155", lw=1)
    ax_cf.set_yticks(y_pos)
    ax_cf.set_yticklabels(cat_labels, fontsize=8.5)
    ax_cf.set_xlabel("Additive Price Premium / Discount (%)")
    ax_cf.set_title("E. Condition & Fuel Powertrain Effects")
    ax_cf.grid(axis="x")

    fig.suptitle(
        "Explainable Boosting Machine (EBM) Glassbox Market Structure — Sri Lanka Dec 2026",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(
        os.path.join(FIGURES_DIR, "fig3_ebm_glassbox_explanations.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    z_vals = oof_export["overprice_z"].clip(-3.8, 3.8).values
    bins = np.linspace(-3.8, 3.8, 65)
    axes[0].hist(z_vals, bins=bins, density=True, color="#cbd5e1", edgecolor="white", alpha=0.85)
    zx = np.linspace(-3.8, 3.8, 300)
    axes[0].plot(zx, norm.pdf(zx), color="#0f172a", lw=2, label="Standard Normal Reference N(0, 1)")
    axes[0].axvspan(-3.8, -0.85, color="#10b981", alpha=0.14, label="Underpriced Deal (Z ≤ -0.85)")
    axes[0].axvspan(-0.85, 0.65, color="#3b82f6", alpha=0.10, label="Fair Market (-0.85 < Z ≤ 0.65)")
    axes[0].axvspan(0.65, 1.2816, color="#f59e0b", alpha=0.14, label="Moderately High (0.65 < Z ≤ 1.28)")
    axes[0].axvspan(1.2816, 3.8, color="#ef4444", alpha=0.14, label="Overpriced Alert (Z > 1.28)")
    axes[0].axvline(-1.2816, color="#0f766e", ls="--", lw=1.3)
    axes[0].axvline(1.2816, color="#be123c", ls="--", lw=1.3)
    axes[0].set_xlabel("Calibrated Overpricing Z-Score")
    axes[0].set_ylabel("Empirical Density")
    axes[0].set_title("A. Sri Lanka Market Overpricing Z-Score Distribution")
    axes[0].legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")
    axes[0].grid(True)

    verdict_order = ["Underpriced Deal", "Fair Market Price", "Moderately High", "Overpriced Alert"]
    v_counts = oof_export["verdict"].value_counts().reindex(verdict_order, fill_value=0)
    v_pcts = v_counts / len(oof_export) * 100.0
    v_colors = ["#10b981", "#2563eb", "#f59e0b", "#ef4444"]
    bars_v = axes[1].bar(verdict_order, v_pcts.values, color=v_colors, width=0.55)
    axes[1].set_ylabel("Share of Live Listings (%)")
    axes[1].set_title("B. Dec 2026 Market Audit Verdict Breakdown")
    axes[1].set_ylim(0, max(v_pcts.values) * 1.2)
    axes[1].grid(axis="y")
    axes[1].tick_params(axis="x", rotation=12)
    for b, cnt in zip(bars_v, v_counts.values):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.8,
            f"{b.get_height():.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Sri Lanka Post-Import-Lift Market Anomaly & Overpricing Audit (Dec 2026)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIGURES_DIR, "fig4_market_overpricing_zscore.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def log_to_dagshub_mlflow(metrics):
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed; skipping DagsHub experiment logging.")
        return

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "sl-vehicle-auditor"))
    with mlflow.start_run(run_name="ebm_ngboost_5fold_cv"):
        mlflow.log_params(
            {
                "cv_folds": 5,
                "ebm_outer_bags": 6,
                "ebm_max_bins": 256,
                "ebm_lr": 0.05,
                "ngb_n_estimators": 450,
                "ngb_lr": 0.03,
                "ngb_base_depth": 5,
                "ngb_minibatch_frac": 0.8,
            }
        )
        for model_name, vals in metrics["models"].items():
            for k, v in vals.items():
                mlflow.log_metric(f"{model_name}_{k}", float(v))
        cal = metrics["ngboost_calibration"]
        for k in (
            "raw_80pct_coverage",
            "conformal_scale_factor",
            "calibrated_80pct_coverage",
            "leasing_15th_pct_floor_empirical_breach",
            "blend_conformal_scale_factor",
            "blend_calibrated_80pct_coverage",
            "blend_leasing_15th_pct_floor_empirical_breach",
        ):
            mlflow.log_metric(f"cal_{k}", float(cal[k]))
        mlflow.log_artifacts(MODELS_DIR, artifact_path="models")
        mlflow.log_artifacts(FIGURES_DIR, artifact_path="figures")
    print(f"Logged experiment metrics and artifacts to MLflow ({tracking_uri})")


def main():
    df_raw = pd.read_csv(CLEAN_CSV)
    y_lkr = df_raw["price_lkr"].values.astype(float)
    y_log = np.log(y_lkr)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    oof_ridge = np.zeros(len(df_raw))
    oof_dt = np.zeros(len(df_raw))
    oof_ebm = np.zeros(len(df_raw))
    oof_ngb_mu = np.zeros(len(df_raw))
    oof_ngb_sd = np.zeros(len(df_raw))

    print(
        f"Running leak-free 5-Fold Cross-Validation on {len(df_raw):,} verified Sri Lankan vehicles...",
        flush=True,
    )

    for fold, (tr, va) in enumerate(kf.split(df_raw), start=1):
        df_tr, bm_counts_tr = engineer_features(df_raw.iloc[tr], brand_model_counts=None)
        df_va, _ = engineer_features(df_raw.iloc[va], brand_model_counts=bm_counts_tr)

        X_tab_tr, X_ebm_tr = prepare_feature_matrices(df_tr)
        X_tab_va, X_ebm_va = prepare_feature_matrices(df_va)

        pre = make_preprocessor()
        X_tr_enc = pre.fit_transform(X_tab_tr, y_log[tr])
        X_va_enc = pre.transform(X_tab_va)

        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr_enc, y_log[tr])
        oof_ridge[va] = ridge.predict(X_va_enc)

        dt = DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=42)
        dt.fit(X_tr_enc, y_log[tr])
        oof_dt[va] = dt.predict(X_va_enc)

        ebm = ExplainableBoostingRegressor(
            interactions=EBM_INTERACTION_PAIRS,
            outer_bags=6,
            max_bins=256,
            max_interaction_bins=32,
            learning_rate=0.05,
            random_state=42,
            n_jobs=1,
        )
        ebm.fit(X_ebm_tr, y_log[tr])
        oof_ebm[va] = ebm.predict(X_ebm_va)

        ngb = NGBRegressor(
            Dist=Normal,
            Base=DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42),
            n_estimators=450,
            learning_rate=0.03,
            minibatch_frac=0.8,
            random_state=42,
            verbose=False,
        )
        ngb.fit(X_tr_enc, y_log[tr])
        dist_va = ngb.pred_dist(X_va_enc)
        oof_ngb_mu[va] = dist_va.loc
        oof_ngb_sd[va] = np.maximum(dist_va.scale, 1e-4)

        fold_ebm_r2 = r2_score(y_log[va], oof_ebm[va])
        fold_ngb_r2 = r2_score(y_log[va], oof_ngb_mu[va])
        print(
            f"  Fold {fold}/5 complete | EBM Val Log R2: {fold_ebm_r2:.4f} | NGBoost Val Log R2: {fold_ngb_r2:.4f}",
            flush=True,
        )

    oof_blend = 0.5 * oof_ebm + 0.5 * oof_ngb_mu

    z_80 = float(norm.ppf(0.90))
    z_15 = float(norm.ppf(0.15))

    raw_in_80 = np.abs(y_log - oof_ngb_mu) <= (z_80 * oof_ngb_sd)
    raw_cov_80 = float(np.mean(raw_in_80) * 100.0)

    ngb_norm_res = np.abs(y_log - oof_ngb_mu) / oof_ngb_sd
    conformal_q80 = float(np.quantile(ngb_norm_res, 0.80))
    scale_cal_factor = conformal_q80 / z_80

    cal_ngb_sd_oof = oof_ngb_sd * scale_cal_factor
    cal_in_80 = np.abs(y_log - oof_ngb_mu) <= (z_80 * cal_ngb_sd_oof)
    cal_cov_80 = float(np.mean(cal_in_80) * 100.0)

    ngb_floor_oof = np.exp(oof_ngb_mu + z_15 * cal_ngb_sd_oof)
    ngb_floor_breach_pct = float(np.mean(y_lkr < ngb_floor_oof) * 100.0)

    blend_norm_res = np.abs(y_log - oof_blend) / oof_ngb_sd
    blend_q80 = float(np.quantile(blend_norm_res, 0.80))
    blend_scale_factor = blend_q80 / z_80
    cal_blend_sd_oof = oof_ngb_sd * blend_scale_factor
    blend_cov_80 = float(np.mean(np.abs(y_log - oof_blend) <= (z_80 * cal_blend_sd_oof)) * 100.0)
    blend_floor_oof = np.exp(oof_blend + z_15 * cal_blend_sd_oof)
    blend_floor_breach_pct = float(np.mean(y_lkr < blend_floor_oof) * 100.0)

    reliability_curve = []
    for nom_p in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        z_p = float(norm.ppf(0.5 + nom_p / 2.0))
        raw_c = float(np.mean(np.abs(y_log - oof_ngb_mu) <= z_p * oof_ngb_sd) * 100.0)
        cal_c = float(np.mean(np.abs(y_log - oof_ngb_mu) <= z_p * cal_ngb_sd_oof) * 100.0)
        reliability_curve.append(
            {
                "nominal_pct": round(nom_p * 100.0, 1),
                "raw_empirical_pct": round(raw_c, 2),
                "calibrated_empirical_pct": round(cal_c, 2),
            }
        )

    metrics = {
        "dataset_rows": int(len(df_raw)),
        "cv_folds": 5,
        "models": {
            "Ridge_Baseline": evaluate_predictions(y_lkr, y_log, oof_ridge),
            "DecisionTree_Baseline": evaluate_predictions(y_lkr, y_log, oof_dt),
            "EBM_Glassbox": evaluate_predictions(y_lkr, y_log, oof_ebm),
            "NGBoost_Probabilistic": evaluate_predictions(y_lkr, y_log, oof_ngb_mu),
            "EBM_NGBoost_Blend": evaluate_predictions(y_lkr, y_log, oof_blend),
        },
        "ngboost_calibration": {
            "raw_80pct_coverage": round(raw_cov_80, 2),
            "conformal_scale_factor": round(float(scale_cal_factor), 4),
            "calibrated_80pct_coverage": round(cal_cov_80, 2),
            "leasing_15th_pct_floor_empirical_breach": round(ngb_floor_breach_pct, 2),
            "blend_conformal_scale_factor": round(float(blend_scale_factor), 4),
            "blend_calibrated_80pct_coverage": round(blend_cov_80, 2),
            "blend_leasing_15th_pct_floor_empirical_breach": round(blend_floor_breach_pct, 2),
            "reliability_curve": reliability_curve,
        },
    }

    print("\n=== 5-FOLD CV BENCHMARK SUMMARY ===")
    for name, m in metrics["models"].items():
        print(
            f"{name:24s} | Log R2: {m['log_r2']:.4f} | Log RMSE: {m['log_rmse']:.4f} | "
            f"MAPE: {m['mape_pct']:5.2f}% | MedAPE: {m['median_ape_pct']:5.2f}% | "
            f"MAE: Rs. {m['mae_lkr']:,.0f}"
        )
    print("\n=== PROBABILISTIC CONFORMAL CALIBRATION ===")
    print(
        json.dumps(
            {k: v for k, v in metrics["ngboost_calibration"].items() if k != "reliability_curve"},
            indent=2,
        )
    )

    print("\nFitting final full-dataset production models...", flush=True)
    df_full, bm_counts_full = engineer_features(df_raw, brand_model_counts=None)
    X_tab_full, X_ebm_full = prepare_feature_matrices(df_full)

    full_pre = make_preprocessor()
    X_full_enc = full_pre.fit_transform(X_tab_full, y_log)

    final_ebm = ExplainableBoostingRegressor(
        interactions=EBM_INTERACTION_PAIRS,
        outer_bags=6,
        max_bins=256,
        max_interaction_bins=32,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
    )
    final_ebm.fit(X_ebm_full, y_log)

    final_ngb = NGBRegressor(
        Dist=Normal,
        Base=DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42),
        n_estimators=450,
        learning_rate=0.03,
        minibatch_frac=0.8,
        random_state=42,
        verbose=False,
    )
    final_ngb.fit(X_full_enc, y_log)

    joblib.dump(full_pre, os.path.join(MODELS_DIR, "preprocessor.pkl"), compress=3)
    joblib.dump(final_ngb, os.path.join(MODELS_DIR, "ngboost_auditor.pkl"), compress=3)
    joblib.dump(final_ebm, os.path.join(MODELS_DIR, "ebm_auditor.pkl"), compress=3)

    brand_models_map = (
        df_full.groupby("brand")["model"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )
    model_defaults = (
        df_full.groupby(["brand", "model"])
        .agg(
            median_cc=("engine_cc", "median"),
            median_year=("year", "median"),
            median_mileage=("mileage_km", "median"),
            median_price=("price_lkr", "median"),
            mode_body=("body", lambda s: s.mode().iloc[0]),
            mode_fuel=("fuel", lambda s: s.mode().iloc[0]),
            mode_trans=("transmission", lambda s: s.mode().iloc[0]),
            count=("price_lkr", "count"),
        )
        .reset_index()
    )
    model_defaults_dict = {
        f"{r['brand']}__{r['model']}": {
            "engine_cc": int(round(r["median_cc"])),
            "year": int(round(r["median_year"])),
            "mileage_km": int(round(r["median_mileage"])),
            "median_price_lkr": int(round(r["median_price"])),
            "body": str(r["mode_body"]),
            "fuel": str(r["mode_fuel"]),
            "transmission": str(r["mode_trans"]),
            "count": int(r["count"]),
        }
        for _, r in model_defaults.iterrows()
    }

    age_peer_stats = compute_age_peer_mileage_stats(df_full)

    metadata = {
        "num_cols": NUM_COLS,
        "te_cols": TE_COLS,
        "ohe_cols": OHE_COLS,
        "ebm_cols": NUM_COLS + TE_COLS + OHE_COLS,
        "conformal_scale_factor": float(scale_cal_factor),
        "blend_conformal_scale_factor": float(blend_scale_factor),
        "brand_model_counts": bm_counts_full,
        "brand_models_map": brand_models_map,
        "model_defaults": model_defaults_dict,
        "age_peer_mileage_stats": age_peer_stats,
        "locations": sorted(df_full["location"].unique().tolist()),
        "conditions": ["Brand New", "Reconditioned", "Used"],
        "fuels": sorted(df_full["fuel"].unique().tolist()),
        "transmissions": sorted(df_full["transmission"].unique().tolist()),
        "bodies": sorted(df_full["body"].unique().tolist()),
    }

    with open(os.path.join(MODELS_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(MODELS_DIR, "lookup_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    oof_export = df_full[
        [
            "ad_id",
            "title",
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
            "is_member",
            "price_lkr",
            "url",
        ]
    ].copy()
    oof_export["fair_value_lkr"] = np.round(np.exp(oof_blend), 0)
    oof_export["ebm_fair_value_lkr"] = np.round(np.exp(oof_ebm), 0)
    oof_export["ngb_fair_value_lkr"] = np.round(np.exp(oof_ngb_mu), 0)
    oof_export["band_low_80_lkr"] = np.round(np.exp(oof_blend - z_80 * cal_blend_sd_oof), 0)
    oof_export["band_high_80_lkr"] = np.round(np.exp(oof_blend + z_80 * cal_blend_sd_oof), 0)
    oof_export["leasing_floor_15_lkr"] = np.round(blend_floor_oof, 0)
    oof_export["overprice_z"] = np.round((y_log - oof_blend) / cal_blend_sd_oof, 3)
    oof_export["pct_vs_fair"] = np.round(
        (oof_export["price_lkr"] / oof_export["fair_value_lkr"] - 1.0) * 100.0, 2
    )
    oof_export["verdict"] = oof_export["overprice_z"].apply(classify_deal_verdict)
    oof_export.to_csv(os.path.join(MODELS_DIR, "market_audit_oof.csv"), index=False)

    print("Generating publication figures in ./reports/figures/ ...")
    save_publication_figures(
        metrics=metrics,
        y_lkr=y_lkr,
        y_log=y_log,
        oof_ngb_mu=oof_ngb_mu,
        oof_ngb_sd=oof_ngb_sd,
        scale_cal_factor=scale_cal_factor,
        oof_export=oof_export,
        final_ebm=final_ebm,
    )

    sample_check = audit_single_vehicle(
        {
            "brand": "Toyota",
            "model": "Aqua",
            "year": 2015,
            "condition": "Used",
            "transmission": "Automatic",
            "body": "Hatchback",
            "fuel": "Hybrid",
            "engine_cc": 1500,
            "mileage_km": 95000,
            "location": "Colombo",
            "is_member": True,
            "asking_price_lkr": 8_200_000,
        },
        preprocessor=full_pre,
        ngb_model=final_ngb,
        ebm_model=final_ebm,
        metadata=metadata,
    )
    print(
        f"\nSample Audit Check (2015 Toyota Aqua Hybrid) -> "
        f"Fair Value: Rs. {sample_check['fair_value_lkr']:,.0f} | "
        f"80% Band: [Rs. {sample_check['band_low_80_lkr']:,.0f} - Rs. {sample_check['band_high_80_lkr']:,.0f}] | "
        f"Verdict: {sample_check['verdict']} (Z={sample_check['z_score']:+.2f})"
    )
    print(f"Saved all production artifacts to ./{MODELS_DIR}/ and ./{FIGURES_DIR}/")
    log_to_dagshub_mlflow(metrics)


if __name__ == "__main__":
    main()
