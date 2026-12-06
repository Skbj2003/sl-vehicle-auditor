# Sri Lanka Post-Import-Lift Vehicle Fair-Value & Overpricing Auditor (Dec 2026)

[![Live Azure App](https://img.shields.io/badge/Azure_Container_Apps-Live_Auditor_App-0078D4?logo=microsoftazure&logoColor=white)](https://sl-vehicle-auditor.yellowwave-996b4e5d.eastasia.azurecontainerapps.io)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset_Corpus-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/SKBJ2003/sri-lanka-vehicles-dec2026)
[![DagsHub MLOps](https://img.shields.io/badge/DagsHub-MLflow_Experiments-FF6F00?logo=dagshub&logoColor=white)](https://dagshub.com/Skbj2003/sl-vehicle-auditor)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](requirements.txt)

An end-to-end classical Machine Learning valuation, glassbox explainability, and probabilistic collateral risk auditing system for Sri Lanka's passenger car market (`Dec 2026`), built for **CM3720 — Machine Learning** to navigate secondary-market price dispersion following the lifting of Sri Lanka's 2020–2024 vehicle import moratorium and the 2025/2026 Gazette per-cubic-centimeter (`cc`) excise duty regime.

- **Public GitHub Repository:** https://github.com/Skbj2003/sl-vehicle-auditor
- **Published Dataset (Hugging Face):** https://huggingface.co/datasets/SKBJ2003/sri-lanka-vehicles-dec2026 (see [`DATASET_CARD.md`](DATASET_CARD.md))
- **Live Deployed Web Application (Azure Container Apps):** https://sl-vehicle-auditor.yellowwave-996b4e5d.eastasia.azurecontainerapps.io
- **DagsHub MLOps & Experiment Tracking:** https://dagshub.com/Skbj2003/sl-vehicle-auditor

---

## Key Engineering Highlights

1. **Zero Synthetic Data & 5-Layer Data Verification (`verify_and_clean.py`):** Audits `11,548` live `ikman.lk` classified listings (`10,554` passenger cars + `994` vans), isolating **`9,023` verified passenger cars** (`85.49%` car retention) with zero missing modeling fields and logging **`2,525` quarantined records** with explicit machine-verifiable `audit_reason` codes.
2. **Pure Classical ML Glassbox + Probabilistic Architecture (`train_models.py`):** Combines **Explainable Boosting Machine (`ExplainableBoostingRegressor`)** for exact additive feature attributions with **Natural Gradient Boosting (`NGBRegressor` with `Normal` distribution)** for heteroscedastic $(\mu(x), \sigma(x))$ log-price density estimation, strictly benchmarked against **Ridge Regression** and a single **Decision Tree Regressor**.
3. **Zero Data Leakage:** Physical vehicle deduplication occurs prior to splitting; `brand_model` frequency priors, `StandardScaler`, `TargetEncoder`, and `OneHotEncoder` are fitted strictly inside each 5-fold cross-validation training split.
4. **Split-Conformal Uncertainty Calibration:** Out-of-fold normalized residuals recalibrate NGBoost's predictive scale so the **80% Fair-Value Band** achieves **`80.00%` empirical out-of-fold coverage** and the **15th-Percentile Leasing Collateral Floor** achieves **`14.41%`** (`14.93%` blend) empirical breach.

---

## 5-Layer Data Integrity Summary

| Verification Gate | Rule Summary | Impact |
| :--- | :--- | :--- |
| **1. Scope & Physical Bounds** | Passenger cars only (`vans` excluded due to missing fuel/transmission/body schema); `1980 <= year <= 2026`; `Rs. 600K <= price_lkr <= Rs. 250M`; `0 <= mileage_km <= 500,000`; UTF-8 mojibake repair (`CoupÃ©/Sports` -> `Coupe/Sports`). | `994` vans + `132` bound outliers quarantined; `92` mojibake strings normalized |
| **2. Category Purity & Tax Floor** | Title regex quarantines commercial lorries/buses/tuk-tuks/quadricycles; removes post-2022 non-EV ads `< Rs. 4.5M` and post-2022 EV ads `< Rs. 3.5M` (lease down-payment traps). | `38` commercial / down-payment traps quarantined |
| **3. Semantic Domain Repair** | Sets EV `engine_cc = 0` (`is_electric = 1`); quarantines non-EV outside `550–6,500 cc`; repairs contradictory `Brand New` claims (`condition_repaired = 1`); maps `Import` (`<= 500 km` -> `Brand New`, else `Reconditioned`); imputes missing `body` via `(brand, model)` mode. | `108` EVs normalized, `30` `Brand New` repaired, `688` `Import` mapped, `647` bodies imputed, `33` invalid `cc` quarantined |
| **4. Anti-Leakage Deduplication** | Sorts newest-first by `posted_date` and deduplicates on `(brand, model, year, mileage_km, engine_cc, price_lkr, location)` before CV splitting. | `1,308` duplicate dealer/seller reposts quarantined |
| **5. Surgical Cohort Typo Filter** | Within `(brand, model, condition, fuel, 3-year cohort)` groups (`n >= 5`), quarantines only `< 0.45x` or `> 2.5x` median decimal/digit typos while retaining genuine `15%–35%` deals/overpriced ads. | `20` extreme price typos quarantined |

---

## 5-Fold Cross-Validation Benchmark (`n = 9,023` Cars)

Target variable: $y_{\log} = \ln(\text{price\_lkr})$, evaluated out-of-fold in both log space and back-transformed Sri Lankan Rupees (`LKR`).

| Model Architecture | Log $R^2$ ↑ | Log RMSE ↓ | MAPE (%) ↓ | Median APE (%) ↓ | MAE (LKR) ↓ | RMSE (LKR) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ridge Regression** *(Linear Baseline)* | `0.9169` | `0.2664` | `19.28%` | `13.26%` | `Rs. 3,546,168` | `Rs. 9,938,514` |
| **Decision Tree Regressor** *(Tree Baseline)* | `0.9380` | `0.2302` | `14.02%` | `6.81%` | `Rs. 2,393,842` | `Rs. 8,115,984` |
| **EBM Glassbox** *(`interpret` Additive GAM)* | `0.9450` | `0.2168` | `13.95%` | `8.27%` | `Rs. 2,722,528` | `Rs. 9,941,520` |
| **NGBoost Probabilistic** *(`Normal` Dist)* | **`0.9600`** | **`0.1850`** | **`11.35%`** | **`6.14%`** | **`Rs. 1,927,043`** | **`Rs. 6,260,552`** |
| **50/50 EBM + NGBoost Blend** *(Production)* | `0.9596` | `0.1858` | `11.48%` | `6.48%` | `Rs. 2,104,120` | `Rs. 7,391,474` |

### Probabilistic Conformal Calibration Scorecard

| Uncertainty Metric | Value | Target |
| :--- | ---: | ---: |
| Raw Uncalibrated NGBoost 80% Interval Coverage | `71.43%` | `80.00%` |
| NGBoost Split-Conformal Scale Factor | `1.2250x` | — |
| **Calibrated NGBoost 80% Fair-Value Band Coverage** | **`80.00%`** | `80.00%` |
| **15th-Percentile Leasing Collateral Floor Breach Rate (NGBoost)** | **`14.41%`** | `15.00%` |
| Production Blend Conformal Scale Factor | `1.2888x` | — |
| **15th-Percentile Leasing Collateral Floor Breach Rate (50/50 Blend)** | **`14.93%`** | `15.00%` |

---

## Production Streamlit Application (`app.py`)

1. **Tab 1 — Buyer Fair-Value & Overpricing Auditor:** Cascading `Brand -> Model` selector with editable specs, calibrated 50/50 EBM + NGBoost Fair Market Value, 80% Fair-Value Band, Z-score Deal Verdict badge, Sri Lankan age-peer Odometer/Wear Sanity Check, interactive probability density chart, exact local EBM LKR waterfall attribution, and comparable live `ikman.lk` listings.
2. **Tab 2 — Leasing & Collateral LTV Risk Calculator:** 15th-percentile conservative collateral floor, multi-tier LTV underwriting table (`50%`, `60%`, `70%`, `80%`), over-financing invoice warnings, and a `-15%` to `+10%` Post-Surcharge Tax-Shift Sensitivity slider.
3. **Tab 3 — 2026 Market Intelligence & EBM Glassbox Explorer:** Interactive global feature importances, learned non-linear curves for Vehicle Age Depreciation, Mileage Decay, Engine CC Gazette Excise Cliffs, Condition/Fuel premiums, CV benchmark table, and NGBoost calibration curve.
4. **Tab 4 — Live Market Anomaly Scanner & Data Verification Audit:** Filterable scanner over all `9,023` out-of-fold audited listings (`Top Undervalued Deals` / `Most Overpriced Listings`) with clickable `ikman.lk` links, paired with the `data_quality_report.json` integrity panel.

---

## Repository Structure & Compact Artifact Sizes

```text
├── app.py                              # 4-Tab Streamlit production application
├── verify_and_clean.py                 # 5-Layer data verification & quarantine pipeline
├── train_models.py                     # Leak-free 5-fold CV, conformal calibration & figures
├── src/
│   └── features.py                     # Shared feature engineering & single-vehicle auditor
├── data/
│   ├── sl_vehicles_raw_10k_dec2026.csv # Read-only raw crawl (11,548 rows)
│   ├── sl_cars_verified_clean.csv      # Verified clean passenger cars (9,023 rows)
│   ├── sl_cars_quarantined_audit.csv   # Quarantined records with audit_reason (2,525 rows)
│   └── data_quality_report.json        # Bounds, repairs & 15 random spot-check URLs
├── models/
│   ├── preprocessor.pkl                # Fitted ColumnTransformer (0.01 MB, compressed)
│   ├── ebm_auditor.pkl                 # Trained EBM Glassbox model (0.32 MB, compressed)
│   ├── ngboost_auditor.pkl             # Trained NGBoost Normal model (1.00 MB, compressed)
│   ├── lookup_metadata.json            # Brand/model defaults & calibration constants (0.17 MB)
│   ├── metrics_summary.json            # 5-fold CV & conformal reliability metrics
│   └── market_audit_oof.csv            # Out-of-fold valuations & Z-scores (2.62 MB)
├── reports/figures/                    # 300-DPI academic report charts (PNG)
├── DATASET_CARD.md                     # Hugging Face Dataset Card
└── requirements.txt                    # Streamlit Community Cloud dependencies
```

---

## Local Setup & Execution

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Run 5-layer data verification pipeline
python verify_and_clean.py

# 2. Run 5-fold CV, conformal calibration, model training & figure export
python train_models.py

# 3. Launch the Streamlit application
streamlit run app.py
```
