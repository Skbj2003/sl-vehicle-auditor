---
pretty_name: Sri Lanka Post-Import-Lift Vehicle Listings & Fair-Value Audit Corpus (Dec 2026)
license: cc-by-nc-4.0
language:
  - en
size_categories:
  - 1K<n<10K
  - 10K<n<100K
task_categories:
  - tabular-regression
tags:
  - tabular-regression
  - automotive
  - vehicle-valuation
  - sri-lanka
  - uncertainty-quantification
  - conformal-prediction
  - explainable-ai
configs:
  - config_name: verified_clean
    default: true
    data_files:
      - split: train
        path: sl_cars_verified_clean.csv
  - config_name: raw_scraped
    data_files:
      - split: train
        path: sl_vehicles_raw_10k_dec2026.csv
  - config_name: quarantined_audit
    data_files:
      - split: train
        path: sl_cars_quarantined_audit.csv
---

# Dataset Card: Sri Lanka Post-Import-Lift Vehicle Listings & Fair-Value Audit Corpus (Dec 2026)

## Dataset Summary

This dataset captures a snapshot of the Sri Lankan secondary and newly re-opened import passenger vehicle market in **December 2026**, following the lifting of Sri Lanka's 2020–2024 passenger vehicle import moratorium and the introduction of revised 2025/2026 Gazette per-cubic-centimeter (`cc`) excise duty slabs.

The release contains three synchronized artifacts:
1. **`sl_vehicles_raw_10k_dec2026.csv` (`11,548` rows, `20` columns):** Unmodified raw crawl of live classified vehicle advertisements (`10,554` passenger car listings and `994` van listings) from `ikman.lk`.
2. **`sl_cars_verified_clean.csv` (`9,023` rows, `25` columns):** Analysis-ready passenger car corpus passing a deterministic **5-Layer Data Integrity & Verification Pipeline** (`85.49%` passenger car retention rate, zero missing values across modeling features).
3. **`sl_cars_quarantined_audit.csv` (`2,525` rows, `26` columns):** Full audit log of every excluded or quarantined listing tagged with its exact machine-verifiable `audit_reason`.

---

## Collection Provenance

- **Source Platform:** Publicly accessible vehicle classifieds on `ikman.lk` (`/en/ads/sri-lanka/cars` and `/en/ads/sri-lanka/vans`).
- **Collection Window:** December 2026.
- **Extraction Mechanism:** Structured extraction from server-rendered `window.initialData` JSON payloads using polite rate-limited HTTP sessions, capturing exact structured vehicle attributes (`brand`, `model`, `trim_edition`, `year`, `condition`, `transmission`, `body`, `fuel`, `engine`, `mileage`), district location, seller membership tier, and timestamp.
- **Zero Synthetic Data Guarantee:** Every row corresponds to a real public listing with a verifiable `ad_id` and canonical `url`. No synthetic rows, oversampled points, or fabricated prices exist anywhere in the corpus.

---

## 5-Layer Data Integrity & Verification Methodology

Raw online vehicle classifieds in Sri Lanka exhibit systematic market-specific distortions: lease down-payment quotes masquerading as full cash prices, commercial trucks/quadricycles listed under passenger cars, multi-branch dealer reposts, and seller condition mislabeling. `verify_and_clean.py` enforces five sequential deterministic gates:

### Gate 1 — Scope & Physical Bounds
- Excludes `vans` (`994` rows) because `ikman.lk` omits `transmission`, `fuel`, and `body` fields on van schemas.
- Enforces non-null core attributes (`price_lkr`, `year`, `brand`, `model`, `condition`, `fuel`, `transmission`, `location`, `is_member`).
- Bounds manufacture year to `1980 <= year <= 2026` (`87` vintage/pre-order outliers quarantined), asking price to `Rs. 600,000 <= price_lkr <= Rs. 250,000,000` (`35` lease-installment/exotic outliers quarantined), and odometer mileage to `0 <= mileage_km <= 500,000` (`10` rows quarantined).
- Normalizes UTF-8 mojibake (`CoupÃ©/Sports` -> `Coupe/Sports` across `92` records).

### Gate 2 — Category Purity & Post-Ban Import Tax-Floor Filter
- Quarantines commercial trucks, heavy vehicles, three-wheelers, and quadricycles misclassified in passenger car listings via title regex (`elf|lorry|truck|freezer|tipper|bus|tractor|three wheel|tuk|excavator|crew cab|qute` -> `20` rows).
- Quarantines post-2022 internal-combustion/hybrid cars priced `< Rs. 4,500,000` (`16` rows) and post-2022 EVs priced `< Rs. 3,500,000` (`2` rows), which violate statutory Sri Lankan import tax floors and represent down-payment advertisements.

### Gate 3 — Domain Semantic Repair
- Normalizes all Electric Vehicles (`is_electric = 1`) to `engine_cc = 0` (`108` EVs) and quarantines non-EV listings outside `550–6,500 cc` (`33` rows).
- Repairs contradictory `Brand New` claims (`year <= 2021` or `mileage_km > 20,000` -> `Used`; `year <= 2024` & `mileage_km > 2,000` -> `Reconditioned`; `30` rows flagged with `condition_repaired = 1`).
- Maps `Import` status (`688` rows) deterministically to `Brand New` (`<= 500 km`) or `Reconditioned` (`> 500 km`).
- Deterministically imputes missing `body` (`647` rows) using `(brand, model)` empirical mode.

### Gate 4 — Anti-Leakage Physical Deduplication
- Sorts newest-first by `posted_date` and removes physical duplicate vehicle listings sharing identical `(brand, model, year, mileage_km, engine_cc, price_lkr, location)` (`1,308` duplicate ads quarantined) **prior to** cross-validation splitting, eliminating train-validation data leakage.

### Gate 5 — Surgical Cohort Typo Quarantine
- Groups listings by `(brand, model, condition, fuel, 3-year cohort)` for cohorts with `n >= 5` and quarantines only extreme decimal/digit typos (`< 0.45x` or `> 2.5x` cohort median price -> `20` rows), preserving legitimate `15%–35%` undervalued deals and overpriced listings required for anomaly auditing.

### Quarantine Breakdown Summary (`2,525` Total Quarantined Rows)

| Audit Reason Code | Quarantined Rows | Description |
| :--- | ---: | :--- |
| `DUPLICATE_VEHICLE_LISTING` | 1,308 | Exact physical vehicle reposts deduplicated before CV |
| `EXCLUDED_VANS_INCOMPLETE_SCHEMA` | 994 | Van category lacking fuel/transmission/body schema |
| `OUT_OF_RANGE_YEAR_VINTAGE_OR_PREORDER` | 87 | Pre-1980 classic/vintage or invalid future year |
| `OUT_OF_MARKET_PRICE_BOUNDS_OR_EXOTIC` | 35 | Outside Rs. 600K – Rs. 250M passenger market bounds |
| `IMPOSSIBLE_ICE_ENGINE_CC` | 33 | Non-EV displacement outside 550 – 6,500 cc |
| `NON_PASSENGER_COMMERCIAL_OR_QUADRICYCLE` | 20 | Commercial lorry/bus/three-wheeler/quadricycle in cars |
| `EXTREME_COHORT_PRICE_TYPO` | 20 | Extreme `< 0.45x` or `> 2.5x` cohort median price typo |
| `POST_2022_BELOW_IMPORT_TAX_FLOOR` | 16 | Post-2022 ICE/Hybrid quote below Rs. 4.5M lease trap |
| `IMPOSSIBLE_MILEAGE` | 10 | Missing or `> 500,000 km` odometer entry |
| `POST_2022_EV_BELOW_TAX_FLOOR` | 2 | Post-2022 EV quote below Rs. 3.5M lease trap |

---

## Schema Dictionary (`sl_cars_verified_clean.csv`)

| Column | Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `url` | `string` | No | Canonical `ikman.lk` advertisement URL |
| `source_platform` | `string` | No | Source marketplace identifier (`ikman.lk`) |
| `vehicle_category` | `string` | No | Vehicle category (`cars`) |
| `ad_id` | `string` | No | Platform-unique listing identifier |
| `title` | `string` | No | Normalized listing headline |
| `price_lkr` | `float64` | No | Full cash asking price in Sri Lankan Rupees (`LKR`), range `600,000`–`250,000,000` |
| `location` | `string` | No | Sri Lankan administrative district (`25` districts) |
| `posted_date` | `string` | No | Timestamp of advertisement publication |
| `is_member` | `bool` | No | `True` for verified commercial dealership/member accounts, `False` for private sellers |
| `description` | `string` | No | Seller free-text vehicle description (cleaned, up to 500 chars) |
| `brand` | `string` | No | Vehicle manufacturer brand (e.g., `Toyota`, `Suzuki`, `Honda`, `BYD`) |
| `model` | `string` | No | Specific model name (e.g., `Aqua`, `Wagon R`, `Raize`, `Vezel`) |
| `trim_edition` | `string` | Yes | Optional seller-entered trim/grade string |
| `year` | `int64` | No | Year of manufacture (`1980`–`2026`) |
| `condition` | `string` | No | Verified semantic condition (`Brand New`, `Reconditioned`, `Used`) |
| `transmission` | `string` | No | Transmission type (`Automatic`, `Manual`, `Tiptronic`) |
| `body` | `string` | No | Body style (`Hatchback`, `SUV / 4x4`, `Saloon`, `MPV`, `Station wagon`, `Coupe/Sports`, `Convertible`, `Unknown`) |
| `fuel` | `string` | No | Powertrain fuel type (`Petrol`, `Hybrid`, `Diesel`, `Electric`) |
| `engine` | `string` | No | Original raw engine capacity string |
| `mileage` | `string` | No | Original raw mileage string |
| `engine_cc` | `float64` | No | Parsed numeric engine capacity in `cc` (`0.0` for EVs; `550`–`6,500` for ICE/Hybrid) |
| `mileage_km` | `float64` | No | Parsed numeric odometer reading in kilometers (`0`–`500,000`) |
| `is_electric` | `int64` | No | Binary indicator (`1` = battery electric vehicle, `0` = ICE/Hybrid) |
| `condition_original` | `string` | No | Raw seller-reported condition prior to Gate 3 semantic repair |
| `condition_repaired` | `int64` | No | Binary audit flag (`1` if contradictory `Brand New` status was repaired) |

---

## Verified Numeric Summary (`n = 9,023`)

- **Asking Price (`price_lkr`):** Min `Rs. 600,000` | Median `Rs. 9,150,000` | Max `Rs. 250,000,000`
- **Manufacture Year (`year`):** `1980` – `2026`
- **Odometer Mileage (`mileage_km`):** Median `50,000 km` (`0` – `500,000 km`)
- **Condition Split:** `Used` (`5,369`), `Reconditioned` (`1,848`), `Brand New` (`1,806`)
- **Powertrain Split:** `Petrol` (`6,100`), `Hybrid` (`1,927`), `Diesel` (`888`), `Electric` (`108`)

---

## Known Limitations

1. **Advertised Asking Prices vs. Final Transaction Prices:** All prices (`price_lkr`) represent seller asking quotes on `ikman.lk` rather than closed Department of Motor Traffic (DMT) transfer deed prices; in Sri Lankan secondary negotiations, final cash settlements typically clear `3%–8%` below initial asking quotes.
2. **Single-Month Cross-Sectional Snapshot (Dec 2026):** The corpus captures market equilibrium in December 2026 following the post-ban import reopening and does not capture multi-year macroeconomic exchange-rate (`LKR/USD`) or interest-rate time series.
3. **Unobserved Mechanical & Accident History:** Classified listings do not expose physical chassis inspection grades, hybrid battery state-of-health (`SoH`) diagnostics, or unreported accident repairs, which explain part of residual within-cohort price dispersion.
4. **Exclusion of Commercial Vans (`994` rows):** Passenger/commercial vans were excluded from the verified modeling corpus because `ikman.lk` omits `fuel`, `transmission`, and `body` fields on van listings.
5. **Regional Listing Concentration:** Consistent with Sri Lanka's vehicle registration density, Western Province districts (`Colombo`, `Gampaha`, `Kalutara`) account for the majority of listings, while rural districts have smaller sample sizes.

---

## Ethical, Legal & Academic Disclaimer

1. **Academic & Non-Commercial Research Only:** This dataset was compiled exclusively for university machine learning research on heteroscedastic valuation, split-conformal uncertainty calibration, and interpretable additive modeling in emerging automotive markets.
2. **Privacy Protection:** No personal phone numbers, seller names, national identity numbers, license plate numbers, or private contact credentials were collected or stored.
3. **Not Financial or Legal Appraisal Advice:** Model valuations and collateral floor estimates derived from advertised asking prices reflect secondary-market listing dynamics (negotiable asking prices rather than closed Department of Motor Traffic transfer deeds) and must be paired with physical mechanical inspection and statutory verification prior to commercial lending or purchase decisions.
