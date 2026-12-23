# Predictive Maintenance Using NASA C-MAPSS (FD001)

An automated end-to-end **Predictive Maintenance & Machine Health Monitoring System** built for a university **Predictive Analytics** semester project. The system ingests multivariate turbofan engine sensor histories from the NASA C-MAPSS FD001 dataset, computes strictly causal time-aware degradation features, predicts **Remaining Useful Life (RUL)** in operating cycles, and presents fleet health, historical cycle simulation, batch file inference, and ML evaluation analytics through a 6-page industrial analytics dashboard.

---

## Original Problem Statement

> **Predict when an industrial machine is likely to fail, based on sensor readings over time.**

---

## Dataset Information

- **Dataset:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) — **FD001** subset
- **Source:** NASA Ames Prognostics Center of Excellence (Saxena & Goebel, 2008)
- **Operating Regime / Fault Mode:** Sea-level operating condition, High-Pressure Compressor (HPC) degradation
- **Files in `data/raw/` (preserved unmodified):**
  - `train_FD001.txt`: 20,631 rows × 26 columns across **100 complete run-to-failure engines** (lifetimes: 128–362 cycles)
  - `test_FD001.txt`: 13,096 rows × 26 columns across **100 unseen truncated engine trajectories** (31–303 recorded cycles)
  - `RUL_FD001.txt`: 100 ground-truth RUL labels at each test engine's last recorded cycle (min: 7, max: 145, mean: 75.52 cycles)
- **Columns:** Engine unit (`unit`), operating cycle (`cycle`), 3 operational settings (`setting_1..3`), and 21 sensors (`sensor_1..21`)
- **Constant / near-zero variance sensors excluded:** `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`
- **Strict Evaluation Rule:** `RUL_FD001.txt` is used exclusively for independent offline evaluation and is **never** used as a prediction input.

---

## Project Architecture

```text
predictive-maintenance/
├── app.py                                   # Flask web server (6 dashboard pages + REST API)
├── requirements.txt                         # Python dependencies
├── README.md                                # Project documentation
├── .gitignore
├── data/
│   └── raw/                                 # Raw unmodified NASA C-MAPSS FD001 files
│       ├── train_FD001.txt
│       ├── test_FD001.txt
│       └── RUL_FD001.txt
├── src/
│   ├── logger.py                            # Project-root anchored structured logging
│   ├── exception.py                         # Custom exception formatting with file/line trace
│   ├── components/
│   │   ├── data_ingestion.py                # Dataset loader & 80/20 engine-level splitter
│   │   ├── rul_creation.py                  # Training RUL label generation (max_cycle - cycle)
│   │   ├── feature_engineering.py           # Strictly causal per-engine time-aware features
│   │   ├── data_transformation.py           # Scikit-learn SimpleImputer + StandardScaler pipeline
│   │   └── model_trainer.py                 # Authoritative CV comparison, tuning & test evaluation
│   ├── pipeline/
│   │   ├── train_pipeline.py                # End-to-end executable training & evaluation pipeline
│   │   └── predict_pipeline.py              # In-memory cached inference pipeline
│   ├── services/
│   │   └── fleet_service.py                 # Fleet cache, historical simulation, CSV/TXT upload validator
│   └── utils/
│       └── maintenance.py                   # Configurable demonstration thresholds & critical metrics
├── templates/
│   └── index.html                           # 6-page responsive industrial analytics dashboard shell
├── static/
│   ├── css/dashboard.css                    # Dark navy/charcoal SaaS design system
│   └── js/dashboard.js                      # Interactive Chart.js visualizations & simulation controller
├── artifacts/                               # Generated locally by train_pipeline.py (gitignored)
│   ├── model.pkl                            # Authoritative deployed Scikit-learn Pipeline
│   ├── preprocessor.pkl                     # Fitted ColumnTransformer preprocessor
│   ├── model_metadata.json                  # Exact metrics, comparison, test predictions & feature importance
│   └── data/                                # Engine-split train.csv & validation.csv
├── results/                                 # Authoritative CSV reports & EDA figures
│   ├── model_comparison.csv
│   ├── model_metrics.csv
│   ├── official_test_metrics.csv
│   ├── official_test_results.csv
│   ├── feature_importance.csv
│   └── figures/
├── notebooks/                               # Course exploration & historical experiment scripts
├── test_ingestion.py                        # Ingestion verification script
└── test_rul.py                              # RUL creation verification script
```

---

## Installation Instructions

### 1. Clone the repository

```bash
git clone https://github.com/keshavyadav293/Predictive-Analysis-Project-Predictive-Maintenance.git
cd Predictive-Analysis-Project-Predictive-Maintenance
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

For notebooks and exploratory/training scripts, install the additional development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

---

## Training & Evaluation Instructions

Run the single authoritative end-to-end training pipeline from the project root:

```bash
python -m src.pipeline.train_pipeline
```

This command automatically:
1. Loads `data/raw/train_FD001.txt`, generates RUL labels, and performs an **80/20 engine-level split** (`RandomState(42)`, 80 training engines / 20 validation engines, zero engine overlap).
2. Builds **117 strictly causal time-aware features** independently per engine (19 base features + 5-cycle & 15-cycle rolling means, rolling standard deviations, consecutive cycle differences, short-vs-medium trends, and cumulative baseline shifts across 14 informative degradation sensors).
3. Benchmarks **Baseline (19 static features)** vs **Time-Aware (117 causal features)** across Linear/Ridge, Random Forest, Gradient Boosting, and HistGradientBoosting using **5-fold engine-grouped `GroupKFold`** cross-validation.
4. Tunes the winning model family with `GridSearchCV` strictly on training engines and evaluates on the held-out 20-engine validation split.
5. Runs independent evaluation on `test_FD001.txt` + `RUL_FD001.txt` (100 unseen engines), including critical maintenance detection metrics (`RUL <= 30` cycles).
6. Saves the single authoritative deployed artifact (`artifacts/model.pkl`), fitted preprocessor (`artifacts/preprocessor.pkl`), full metadata (`artifacts/model_metadata.json`), and CSV reports in `results/`.

---

## Application Startup Instructions

Start the Flask predictive maintenance dashboard from the project root:

```bash
python app.py
```

Open your browser at:

```text
http://127.0.0.1:5000
```

By default, Flask debug mode is **disabled** (`FLASK_DEBUG=0`). To override host or port:

```powershell
$env:PORT="5000"; $env:FLASK_HOST="127.0.0.1"; python app.py
```

---

## Dashboard Functionality

The dashboard replaces the original manual 19-input form with a 6-page automated fleet analytics interface:

1. **Overview (`/`):** Fleet KPI cards (100 monitored engines, Critical/Warning/Normal counts, average predicted RUL, earliest maintenance engine), 4 interactive Chart.js visualizations (fleet RUL comparison, status distribution, lowest-RUL engines, RUL histogram), priority ranking list, and a searchable/sortable/filterable fleet table.
2. **Engine Analysis (`/engine` and `/engine/<unit_id>`):** Searchable engine selector, recorded cycle selector, interactive sensor channel switcher (all 15 active sensors with physical descriptions and units), Predicted RUL trajectory with threshold reference lines, raw sensor readings overlaid with 5-cycle and 15-cycle rolling averages, recent degradation trend plot, and **Historical Simulation Mode** (slider + Play/Pause/Step controls clearly labeled as historical replay of recorded NASA FD001 cycles).
3. **Maintenance Center (`/maintenance`):** Critical engine alerts, Warning engine alerts, full fleet priority queue sorted by predicted RUL, recommended inspection actions, and **configurable demonstration thresholds** (default: Critical ≤ 30 cycles, Warning ≤ 60 cycles, Normal > 60 cycles) with explicit separation between ML predictions and threshold rules.
4. **Upload & Predict (`/upload`):** Drag-and-drop `.csv` / `.txt` upload supporting both headered CSV/TXT and headerless 26-column NASA C-MAPSS files, multi-engine support, schema and numeric validation with clear error messages, downloadable sample dataset (`/api/upload/sample`), batch prediction results table, and downloadable CSV results.
5. **Model Performance (`/performance`):** Deployed final model specification, dataset split governance, clearly separated **Validation** vs **Official Independent NASA Test** metrics (MAE, RMSE, R²), Critical Maintenance Detection precision/recall/F1/confusion matrices (including missed critical engines), Baseline vs Time-Aware comparison table and chart, top 15 feature importances, Actual vs Predicted RUL scatter plot, and Residual Distribution histogram.
6. **Project Information (`/project`):** Complete academic documentation covering the problem statement, RUL definition, NASA C-MAPSS dataset, leakage-free ML methodology, system architecture, tech stack, and known limitations.

### REST API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | `GET` | Model readiness, active feature count, fleet size |
| `/api/fleet` | `GET` | Fleet KPIs, distributions, priority ranking, searchable/sortable table |
| `/api/engines` | `GET` | Engine selector metadata list |
| `/api/engine/<unit_id>` | `GET` | Full causal history, predicted RUL trajectory, sensor trends & snapshot |
| `/api/maintenance` | `GET` | Critical/Warning alerts & sorted priority queue for active thresholds |
| `/api/upload` | `POST` | Validate CSV/TXT sensor upload and return latest-cycle predictions per engine |
| `/api/upload/sample` | `GET` | Download real 6-engine NASA FD001 sample CSV for testing |
| `/api/performance` | `GET` | Authoritative deployed model metrics, comparisons, test scatter & feature importance |

---

## Actual Model Performance

All metrics below are generated directly by `python -m src.pipeline.train_pipeline` and correspond to the exact deployed model (`artifacts/model.pkl`).

### Baseline vs Time-Aware Comparison (5-Fold Engine-Grouped CV & 20-Engine Validation Split)

| Candidate Model | Feature Set | Features | 5-Fold CV MAE | Validation MAE | Validation RMSE | Validation R² |
|---|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Time-Aware)** | **Time-Aware** | **117** | **21.2957** | **21.3670** | **33.2175** | **0.7863** |
| RandomForest (Time-Aware) | Time-Aware | 117 | 22.2741 | 23.2696 | 33.9671 | 0.7765 |
| GradientBoosting (Time-Aware) | Time-Aware | 117 | 22.6376 | 23.7381 | 34.4241 | 0.7704 |
| GradientBoosting (Baseline) | Baseline | 19 | 25.7211 | 27.8745 | 39.1332 | 0.7033 |
| RandomForest (Baseline) | Baseline | 19 | 25.7758 | 27.7015 | 39.2480 | 0.7016 |
| HistGradientBoosting (Baseline) | Baseline | 19 | 26.0021 | 27.9518 | 39.2952 | 0.7009 |
| LinearRegression (Baseline) | Baseline | 19 | 30.6593 | 31.7578 | 42.1910 | 0.6552 |
| Ridge Regression (Time-Aware) | Time-Aware | 117 | 30.9823 | 30.9005 | 42.6892 | 0.6470 |

### Final Deployed Model — `HistGradientBoosting (Tuned, Time-Aware)`

- **Best Tuned Parameters:** `learning_rate=0.08`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=0.0`
- **Tuned 5-Fold GroupKFold CV MAE:** **20.9535 cycles**
- **Top Predictive Features (Validation Permutation Importance):** `sensor_11_delta_baseline` (22.48%), `cycle` (21.62%)

| Evaluation Split | Engines Evaluated | MAE (cycles) | RMSE (cycles) | R² Score | Critical Precision (≤30) | Critical Recall (≤30) | Critical F1 | Missed Critical | 3-Tier Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation Split** (all observations) | 20 (4,291 rows) | 21.4475 | 33.4300 | 0.7835 | 93.97% | 93.06% | 93.52% | 43 / 620 obs | 95.53% |
| **Official Independent NASA Test** (latest cycle) | **100** | **13.9473** | **20.9152** | **0.7467** | **100.00%** | **88.00%** | **93.62%** | **3 / 25 engines** | **95.00%** |

> Compared against the previous static-feature notebook Gradient Boosting evaluation (`MAE = 17.66`, `RMSE = 24.13`, `R² = 0.6628`), the unified time-aware `HistGradientBoosting` pipeline reduces official NASA test MAE by **21.0%** (`17.66 → 13.95` cycles) and improves R² from **0.6628 to 0.7467**.

---

## Course Unit-wise Progress

- **Unit 1 — Project Setup:** Repository layout, virtual environment, dependencies, `.gitignore`, and Git setup.
- **Unit 2 — Logging, Exceptions & Data Ingestion:** Whitespace-separated NASA dataset loader, custom exception tracing, and structured logging.
- **Unit 3 — EDA & Baseline Model:** Variance analysis identifying 6 constant sensors, engine lifetime distributions, sensor trend figures, RUL creation, and baseline Linear Regression (`MAE 32.89`).
- **Unit 4 — Ingestion & Transformation Pipeline:** Reproducible 80/20 engine-level split (`RandomState(42)`) and Scikit-learn `SimpleImputer` + `StandardScaler` preprocessing pipeline.
- **Unit 5 — Model Training & Hyperparameter Tuning:** 5-fold engine-grouped `GroupKFold` CV and `GridSearchCV` tuning.
- **Unit 6 — Time-Aware Modeling, Unified Pipeline & Industrial Dashboard:** Resolved competing model artifacts into one authoritative `train_pipeline.py`, engineered 117 strictly causal temporal features, evaluated critical maintenance detection on the official NASA test set, and built the 6-page Flask analytics dashboard.

---

## Known Limitations

- **Single Operating Regime & Fault Mode (FD001):** Trained on sea-level HPC degradation data; multi-regime subsets (FD002/FD004) require regime-normalized scaling and multi-condition training.
- **Operating Cycles Only:** RUL is expressed solely in operating cycles and is not converted into hours or days without a valid duty-cycle conversion basis.
- **Demonstration Maintenance Thresholds:** Critical (≤30 cycles), Warning (31–60 cycles), and Normal (>60 cycles) are configurable project demonstration thresholds, not certified aviation safety limits.
- **Historical Simulation vs Real-Time IoT:** Cycle playback simulates engine operation using historical NASA FD001 sensor records rather than live industrial sensor telemetry.
- **No Fabricated Confidence Scores:** The interface deliberately omits arbitrary health percentages or uncalibrated failure probabilities.

---

## Deployment Instructions

The repository includes the trained inference model and metadata in `artifacts/`. Keep both files in Git so hosted deployments can load the model.

### Render

This repository includes `render.yaml`. In Render, create a new Blueprint and select this GitHub repository. Render uses the pinned Python version, installs `requirements.txt`, starts the app with Gunicorn, and checks `/api/health`.

### Vercel

Import this repository as a new Vercel project with the repository root as its Root Directory. Vercel detects the Flask app in `app.py` and installs dependencies from `requirements.txt`; no custom build command is needed. The serverless upload limit is 4 MB to stay below Vercel's function request-body limit. For larger uploads or a persistent Python service, use the Render deployment.

### Local production server

Do **not** run Flask's built-in development server with `debug=True` in production. For local production-style serving:

- **Windows (Waitress):**
  ```powershell
  pip install waitress
  waitress-serve --host=127.0.0.1 --port=5000 app:app
  ```
- **Linux / macOS (Gunicorn):**
  ```bash
  pip install gunicorn
  gunicorn --bind 0.0.0.0:5000 --workers 2 app:app
  ```

---

## Repository

[Predictive Maintenance Project on GitHub](https://github.com/keshavyadav293/Predictive-Analysis-Project-Predictive-Maintenance)
