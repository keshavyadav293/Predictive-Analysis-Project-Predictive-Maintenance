# Implementation Analysis — End-to-End Data Science Lifecycle

**Project:** Predictive Maintenance Using NASA C-MAPSS (FD001)  
**Course:** Predictive Analytics (University Semester Project)  
**Original Problem Statement:** *"Predict when an industrial machine is likely to fail, based on sensor readings over time."*

This document provides a complete, start-to-end technical analysis of everything accomplished in this project across the full **Data Science Lifecycle**—from initial problem framing, exploratory data analysis, and baseline modeling through pipeline unification, strictly causal temporal feature engineering, hyperparameter tuning, independent NASA test evaluation, production-grade dashboard engineering, and quality verification.

---

## 1. Lifecycle Overview

```text
1. Problem Framing & Business Understanding
        │
        ▼
2. Data Acquisition & Ingestion (NASA C-MAPSS FD001)
        │
        ▼
3. Exploratory Data Analysis (EDA) & Data Quality Audit
        │
        ▼
4. Target Engineering (RUL) & Leakage-Free Engine Splitting
        │
        ▼
5. Baseline Modeling & Architectural Audit (Units 3–5)
        │
        ▼
6. Strictly Causal Time-Aware Feature Engineering (19 → 117 features)
        │
        ▼
7. Model Comparison (5-Fold GroupKFold CV) & Hyperparameter Tuning
        │
        ▼
8. Independent Official Test Evaluation & Critical Alert Analysis
        │
        ▼
9. Deployment Architecture (Cached Flask API + 6-Page Dashboard)
        │
        ▼
10. Automated Testing, Live Browser QA & Known Limitations
```

---

## 2. Stage 1 — Problem Framing & Domain Understanding

Industrial rotating machinery such as turbofan engines degrades gradually over operating cycles. Traditional maintenance strategies have severe trade-offs:
- **Reactive maintenance** (run-to-failure) risks catastrophic equipment damage and unscheduled downtime.
- **Preventive fixed-interval maintenance** replaces healthy components prematurely, inflating operating costs.

**Condition-Based Predictive Maintenance** reframes the problem as a **supervised regression task**:
- **Input:** Multivariate historical operational settings and sensor readings collected across operating cycles $1, 2, \dots, t$ for each engine.
- **Target:** **Remaining Useful Life (RUL)** — the number of remaining operating cycles until engine failure.
- **Decision Layer (separate from ML prediction):** Map predicted RUL onto configurable project demonstration thresholds (`Critical ≤ 30 cycles`, `Warning 31–60 cycles`, `Normal > 60 cycles`) to prioritize inspections without fabricating failure probabilities or invalid cycle-to-hour conversions.

---

## 3. Stage 2 — Data Acquisition & Ingestion

### Dataset Source & Structure
The project uses the **NASA C-MAPSS FD001** (Commercial Modular Aero-Propulsion System Simulation) benchmark dataset stored unmodified in `data/raw/`:

| File | Dimensions | Description | Role in Lifecycle |
|---|---:|---|---|
| `train_FD001.txt` | 20,631 rows × 26 cols | 100 complete run-to-failure turbofan trajectories (lifetimes: 128–362 cycles) | Training (80 engines) + Validation (20 engines) |
| `test_FD001.txt` | 13,096 rows × 26 cols | 100 unseen trajectories truncated before failure (31–303 cycles) | Live Fleet Monitoring & Independent Official Test |
| `RUL_FD001.txt` | 100 rows × 1 col | Ground-truth remaining cycles at each test engine's last cycle (min: 7, max: 145, mean: 75.52) | **Offline evaluation ONLY** (never used as model input) |

### Engineering Implementation (`src/components/data_ingestion.py`, `src/logger.py`, `src/exception.py`)
- Built a reusable whitespace-delimited loader (`load_data`) that strips trailing empty whitespace columns inherent in NASA raw files, validates the 26-column schema (`unit`, `cycle`, `setting_1..3`, `sensor_1..21`), and logs all pipeline milestones.
- Implemented `CustomException` (`src/exception.py`) to capture exact script path, line number, and error message on failure.
- Anchored `src/logger.py` to `PROJECT_ROOT` so execution works reliably from any working directory.
- Verified ingestion independently via `test_ingestion.py`.

---

## 4. Stage 3 — Exploratory Data Analysis (EDA)

Performed in `notebooks/01_data_understanding.py` and `notebooks/01_data_understanding.ipynb`, producing visual figures saved in `results/figures/`.

### Key Data Quality & Statistical Findings
- **Missing Values:** `0` across all 20,631 training rows and 26 columns.
- **Duplicate Rows:** `0`.
- **Unique Engine Units:** `100` in training, `100` in testing.
- **Engine Lifetime Spread (Training):** Mean ~206.3 cycles, min `128` cycles, max `362` cycles — demonstrating wide unit-to-unit variability in natural lifespan.
- **Constant / Near-Zero Variance Sensors Identified:**
  - `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19` have zero or near-zero standard deviation (`< 1e-10`) in FD001 and carry no degradation information.
  - `setting_3` is constant (`100.0`), while `sensor_6` has very low variance (`std = 0.0014`).
- **Degradation Signal Discovery:** 14 sensors (`sensor_2`, `sensor_3`, `sensor_4`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`) exhibit monotonic upward or downward drift as engines approach High-Pressure Compressor (HPC) failure.
- **True Official Test Risk Distribution (`RUL_FD001.txt` at 30/60 thresholds):**
  - Critical (`≤ 30` cycles): **25 engines**
  - Warning (`31–60` cycles): **14 engines**
  - Normal (`> 60` cycles): **61 engines**

---

## 5. Stage 4 — Target Creation & Leakage-Free Data Splitting

### RUL Label Construction (`src/components/rul_creation.py`)
For each training engine $u$, failure occurs at its final recorded cycle $T_u = \max(\text{cycle}_u)$. Each observation at cycle $t$ receives:

$$\text{RUL}_{u,t} = T_u - t$$

Resulting training target statistics (`test_rul.py`): mean = `107.81`, std = `68.88`, min = `0`, median = `103`, max = `361`.

### Preventing Engine-Level Data Leakage (`src/components/data_ingestion.py`)
A classic time-series pitfall is performing a random row-level `train_test_split`, which puts cycle $t$ of Engine #12 in training and cycle $t+1$ of Engine #12 in validation—inflating accuracy artificially.

This project enforces **strict engine-level separation**:
- **Holdout Split:** Deterministic `np.random.RandomState(42).permutation` across the 100 unique engine IDs → **80 training engines** (`16,340` rows) and **20 validation engines** (`4,291` rows), with programmatic overlap assertions verifying `0` shared units.
- **Cross-Validation:** **5-fold `GroupKFold`** grouped by `unit` so every validation fold tests generalization on completely unseen engines.
- **Preprocessing Fit Policy:** `SimpleImputer(strategy="median")` + `StandardScaler()` inside a Scikit-learn `ColumnTransformer` (`src/components/data_transformation.py`) is fit exclusively inside training folds / training split—never on validation or test data.

---

## 6. Stage 5 — Initial Baselines & Project Audit (Units 3–5)

### Early Progression
1. **Unit 3 Baseline (`notebooks/02_baseline_model.py`):** Plain Linear Regression on 19 static features achieved validation `MAE = 32.8938`, `RMSE = 42.9805`, `R² = 0.6421`.
2. **Unit 5 Component Trainer (`src/components/model_trainer.py`):** Tuned Random Forest on 19 static features achieved validation `MAE = 27.6525`, `RMSE = 39.1985`, `R² = 0.7024`, saved to `artifacts/model.pkl` (18.3 MB).
3. **Separate Notebook Experiments (`notebooks/03–05`):** Trained an untuned Gradient Boosting Regressor without the preprocessing pipeline (`models/gradient_boosting_rul.pkl`) and evaluated it on the official NASA test set (`MAE = 17.6579`, `RMSE = 24.1318`, `R² = 0.6628`).

### Critical Gaps Found & Resolved in Final Audit
| Issue Discovered | Impact | Resolution Implemented |
|---|---|---|
| Competing model artifacts (`artifacts/model.pkl` vs `models/gradient_boosting_rul.pkl`) | Deployed app used Random Forest while official test metrics reported Gradient Boosting | Consolidated into one authoritative `train_pipeline.py` saving `artifacts/model.pkl` + `artifacts/model_metadata.json` |
| Empty `src/pipeline/train_pipeline.py` | No single reproducible end-to-end training entry point | Implemented complete runnable `python -m src.pipeline.train_pipeline` |
| Static 19-feature snapshots only | Ignored temporal sensor trajectory required by the problem statement | Engineered 117 strictly causal per-engine time-aware features |
| Per-request `joblib.load()` in `PredictPipeline` | Unnecessary disk I/O latency on every prediction | Added mtime-aware in-memory caching of model, metadata, and fleet predictions |
| Manual 19-field HTML form in `app.py` | Unusable as an automated predictive maintenance platform | Replaced with 6-page automated fleet monitoring, simulation, upload, and ML analytics dashboard |

---

## 7. Stage 6 — Strictly Causal Time-Aware Feature Engineering

Implemented in `src/components/feature_engineering.py` (`build_time_aware_features`) and shared identically by training, validation, official test evaluation, fleet monitoring, and uploaded file inference.

### Feature Design (19 Base + 98 Engineered = 117 Features)
For each of the **14 informative degradation sensors** (`sensor_2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21`), computed **independently per engine (`groupby("unit")`)** sorted chronologically by `cycle`:

| Feature Group | Window / Formula | Physical Intuition |
|---|---|---|
| **Short-term rolling mean** | `roll_mean_5` (`window=5, min_periods=1`) | Smooths high-frequency sensor noise over recent 5 cycles |
| **Medium-term rolling mean** | `roll_mean_15` (`window=15, min_periods=1`) | Captures medium-term operational baseline |
| **Short & medium rolling std** | `roll_std_5`, `roll_std_15` (`.fillna(0.0)`) | Measures sensor instability/volatility as components wear |
| **Consecutive cycle change** | `diff_1 = x(t) - x(t-1)` (`.fillna(0.0)`) | Captures sudden cycle-to-cycle step shifts |
| **Recent degradation trend** | `trend_5_15 = roll_mean_5 - roll_mean_15` | Measures accelerating short-term divergence from recent history |
| **Engine baseline shift** | `delta_baseline = roll_mean_5 - expanding_mean(1..t)` | Removes manufacturing unit-to-unit baseline offset and isolates true wear |

### Strict Causality Verification
- Every transformation uses **only observations at or before cycle $t$** (zero centered windows, zero future shifts, zero engine `max_cycle` usage).
- Programmatically verified during QA: truncating Engine #31 to cycles `1..50` and running fresh inference yielded `159.4069` cycles, matching cycle 50 inside the full 196-cycle history (`159.41` cycles).

---

## 8. Stage 7 — Model Comparison, Selection & Hyperparameter Tuning

All 8 candidate configurations (4 model families × Baseline vs. Time-Aware features) were benchmarked on the **80-engine training split using 5-fold `GroupKFold`** (`src/components/model_trainer.py`). The official NASA test set was **never** accessed during model selection or tuning.

### Complete Model Comparison Results

| Rank | Candidate Model | Feature Set | Features | 5-Fold CV MAE | 5-Fold CV RMSE | Val MAE (20 eng) | Val RMSE | Val R² |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **HistGradientBoosting (Time-Aware)** | **Time-Aware** | **117** | **21.2957** | 33.8968 | **21.3670** | **33.2175** | **0.7863** |
| 2 | RandomForest (Time-Aware) | Time-Aware | 117 | 22.2741 | 33.3190 | 23.2696 | 33.9671 | 0.7765 |
| 3 | GradientBoosting (Time-Aware) | Time-Aware | 117 | 22.6376 | 33.1234 | 23.7381 | 34.4241 | 0.7704 |
| 4 | GradientBoosting (Baseline) | Baseline | 19 | 25.7211 | 36.4694 | 27.8745 | 39.1332 | 0.7033 |
| 5 | RandomForest (Baseline) | Baseline | 19 | 25.7758 | 36.9468 | 27.7015 | 39.2480 | 0.7016 |
| 6 | HistGradientBoosting (Baseline) | Baseline | 19 | 26.0021 | 37.1011 | 27.9518 | 39.2952 | 0.7009 |
| 7 | LinearRegression (Baseline) | Baseline | 19 | 30.6593 | 40.1749 | 31.7578 | 42.1910 | 0.6552 |
| 8 | Ridge Regression (Time-Aware) | Time-Aware | 117 | 30.9823 | 41.0738 | 30.9005 | 42.6892 | 0.6470 |

### Why Time-Aware Tree Models Dominated
1. Every tree ensemble dropped CV MAE by **~3.1 to 4.7 cycles** when moving from static 19 features to causal 117 features.
2. Linear/Ridge models barely moved (`30.66` vs `30.98`), confirming that turbofan degradation exhibits **strongly nonlinear sensor interactions** across operating life.
3. **HistGradientBoosting (Time-Aware)** achieved the best CV MAE (`21.2957`) and compact model size (`~965 KB` vs `18.3 MB` for Random Forest).

### Hyperparameter Tuning (`GridSearchCV` + 5-Fold `GroupKFold`)
- **Search Space:** `learning_rate ∈ {0.03, 0.05, 0.08}`, `max_iter ∈ {120, 200}`, `max_leaf_nodes ∈ {15, 31}`, `min_samples_leaf ∈ {20, 40}`, `l2_regularization ∈ {0.0, 1.0}`.
- **Selected Best Parameters:** `learning_rate=0.08`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=0.0`.
- **Tuned 5-Fold GroupKFold CV MAE:** **`20.9535` cycles** (improved from `21.2957`).

---

## 9. Stage 8 — Independent Official NASA Test Evaluation & Interpretability

### Validation vs. Independent Official NASA Test Performance

| Metric | Validation Split (20 engines, 4,291 obs) | Official NASA Test (100 unseen engines) | Previous Static Baseline Test (Notebook GB) |
|---|---:|---:|---:|
| **MAE (cycles)** | 21.4475 | **13.9473** | 17.6579 *(−21.0% error reduction)* |
| **RMSE (cycles)** | 33.4300 | **20.9152** | 24.1318 *(−13.3% error reduction)* |
| **R² Score** | 0.7835 | **0.7467** | 0.6628 *(+0.0839 improvement)* |

*(Note: Official test MAE is lower than full-trajectory validation MAE because `train_FD001` validation includes early healthy cycles with RUL up to 361 where sensor wear has not begun, whereas `RUL_FD001` focuses on truncated engines with true RUL between 7 and 145 cycles.)*

### Critical Maintenance Detection Performance (`RUL ≤ 30` Cycles)

| Metric | Official NASA Test (100 Engines) | Validation Split (4,291 Observations) |
|---|---:|---:|
| **Actual Critical** | 25 engines | 620 observations |
| **Predicted Critical** | 22 engines | 614 observations |
| **True Positives (Caught)** | **22** | **577** |
| **False Positives (False Alarms)** | **0** | **37** |
| **Missed Critical (False Negatives)** | **3 / 25** | **43 / 620** |
| **True Negatives** | **75** | **3,634** |
| **Critical Precision** | **100.00%** | **93.97%** |
| **Critical Recall** | **88.00%** | **93.06%** |
| **Critical F1 Score** | **93.62%** | **93.52%** |
| **3-Tier Maintenance Accuracy (Crit/Warn/Norm)** | **95.00%** | **95.53%** |

### Feature Importance Findings (Validation Permutation Importance on MAE)
Top 10 drivers of deployed model accuracy (`results/feature_importance.csv`):
1. `sensor_11_delta_baseline` (**22.48%**) — HPC Outlet Static Pressure (`Ps30`) drift from engine's own causal baseline
2. `cycle` (**21.62%**) — Current operating cycle age
3. `sensor_12_delta_baseline` (**7.85%**) — Fuel Flow Ratio (`phi`) baseline drift
4. `sensor_4_delta_baseline` (**6.75%**) — LPT Outlet Temperature (`T50`) baseline drift
5. `sensor_7_delta_baseline` (**4.82%**) — HPC Outlet Total Pressure (`P30`) baseline drift
6. `sensor_9_delta_baseline` (**4.24%**) — Physical Core Speed (`Nc`) baseline drift
7. `sensor_20_delta_baseline` (**3.52%**) — HPT Coolant Bleed (`W31`) baseline drift
8. `sensor_15_delta_baseline` (**3.28%**) — Bypass Ratio (`BPR`) baseline drift
9. `sensor_13_delta_baseline` (**2.91%**) — Corrected Fan Speed (`NRf`) baseline drift
10. `sensor_14_roll_mean_15` (**2.61%**) — Corrected Core Speed (`NRc`) 15-cycle rolling mean

**Domain Takeaway:** Eight of the top ten predictors are `delta_baseline` features—directly validating that measuring **within-engine physical drift relative to each engine's own historical baseline** is dramatically more informative than raw single-cycle sensor values, and specifically highlights High-Pressure Compressor (`Ps30`, `P30`, `T50`, `phi`) degradation matching FD001's simulated fault physics.

---

## 10. Stage 9 — Application Architecture & Dashboard Engineering

### Backend (`app.py` + `src/services/fleet_service.py`)
- **Zero Manual Inputs:** Automatically retrieves sensor trajectories from `data/raw/test_FD001.txt` or validates uploaded `.csv`/`.txt` files (supporting both headered CSV/TXT and headerless 26-column NASA formats, multi-engine uploads, and downloadable CSV output).
- **8 REST Endpoints:** `/api/health`, `/api/fleet`, `/api/engines`, `/api/engine/<unit_id>`, `/api/maintenance`, `/api/upload`, `/api/upload/sample`, `/api/performance`.
- **Production Safety:** `FLASK_DEBUG` defaults to `0` (`debug=False`), 16 MB upload cap, structured exception logging, and graceful 400/404/413/500 JSON responses.

### Frontend (`templates/index.html`, `static/css/dashboard.css`, `static/js/dashboard.js`)
- **6 Dedicated Operational Pages:**
  1. **Fleet Overview (`/`):** 6 live KPI cards, 4 interactive Chart.js charts (fleet comparison, status doughnut, lowest-RUL ranking, RUL distribution histogram), priority queue, and searchable/filterable/sortable 100-engine registry.
  2. **Engine Analysis (`/engine`):** Searchable engine & cycle selectors, 15-sensor channel switcher with NASA physical units, Predicted RUL trajectory with threshold bands, raw vs. 5/15-cycle rolling averages, recent degradation trend plot, cycle sensor snapshot, and **Historical Simulation Mode** (slider + Play/Pause/Step controls clearly marked as historical NASA cycle replay).
  3. **Maintenance Center (`/maintenance`):** Critical & Warning alert panels, full RUL-sorted maintenance queue, recommended inspection actions, and live configurable demonstration thresholds.
  4. **Upload & Predict (`/upload`):** Drag-and-drop file uploader, schema instructions, validation report with warnings/errors, sample NASA CSV download, batch results table, and CSV export.
  5. **Model Performance (`/performance`):** Deployed model metadata, clearly separated Validation vs. Official NASA Test cards, Critical Maintenance Detection confusion matrices, Baseline vs. Time-Aware comparison chart & table, Feature Importance chart, Actual vs. Predicted scatter plot, and Residual Distribution histogram.
  6. **Project Information (`/project`):** Complete viva-ready problem statement, dataset overview, methodology, architecture, technologies, and engineering limitations.

---

## 11. Stage 10 — Verification, Testing & Known Limitations

### Verification Performed
- **End-to-End Pipeline Run:** `python -m src.pipeline.train_pipeline` completed with exit code `0`, generating `artifacts/model.pkl`, `artifacts/preprocessor.pkl`, `artifacts/model_metadata.json`, and all 5 authoritative CSV reports in `results/`.
- **Automated Flask & Causality Suite:** Verified HTTP 200 across all 6 pages and 8 APIs; verified strict causality (zero future leakage on truncated Engine #31); verified custom threshold updates and 400/404 rejection on invalid thresholds/engine IDs/cycles; verified `/api/upload` with 6-engine headered CSV, headerless NASA TXT, and invalid file rejections.
- **Legacy Unit Scripts:** Verified `test_ingestion.py` and `test_rul.py` continue to pass.
- **Live Browser QA:** Verified all 6 pages, interactive charts, Historical Simulation playback, Maintenance Center threshold updates, zero browser console errors, and mobile (`390×844`) responsive layout.

### Known Limitations & Future Improvements
1. **FD001 Scope:** Model is trained on a single operating condition (sea level) and single fault mode (HPC). Expanding to FD002/FD003/FD004 requires operating-regime clustering (`setting_1..3`) and regime-normalized sensor baselines.
2. **Cycle-Only Units:** Predictions remain in operating cycles; converting to flight hours or calendar days requires verified equipment duty-cycle metadata.
3. **Asymmetric Maintenance Cost:** In safety-critical aviation/industrial settings, missing a critical engine (3/25 FN) is costlier than an early warning; future work can explore asymmetric loss functions (e.g., NASA PHM08 exponential scoring loss) or quantile regression intervals.
4. **Demonstration Thresholds & Historical Simulation:** Maintenance tiers (`30` / `60` cycles) are project demonstration settings (not certified safety limits), and simulation replays historical NASA records rather than live IoT streams.
