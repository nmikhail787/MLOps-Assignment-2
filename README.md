# ADSP 31021 — Assignment 2: Feature Store

End-to-end ML pipeline on the CrossFit Open `athletes.csv` dataset, with Feast
as the feature store and MLflow for experiment tracking.

## 1. Dataset & assumptions

Raw data: `athletes.csv` (423,006 rows, 27 columns — the CrossFit Open
athlete export). Target: `total_lift = deadlift + candj + snatch + backsq`,
predicted from athlete demographics and self-reported training history.
The four lift components are excluded from the feature set since they sum
exactly to the target (label leakage).

Cleaning drops rows missing core demographics/lifts/survey fields, filters
sentinel values (`gender == "--"`) and physically implausible outliers
(height/weight/age/lift bounds — see `src/clean.py`), and treats
`"Decline to answer|"` survey responses as missing. This reduces the raw
423,006 rows to **30,190** clean rows (7.1%) — most of the loss is athletes
who never logged lift numbers, not the outlier filters.

Feast requires an entity key and event timestamp per row; `athlete_id` is
already unique and is used as the entity key. The raw data has no real
event time (these aren't time-varying observations), so a synthetic
constant `event_timestamp` is assigned — documented here since it's a
deviation from Feast's typical time-series use case.

## 2. MLOps platform: MLflow

Chosen because Section 6 requires experiment tracking that documents
parameters, feature versions, and results per run — MLflow's tracking API
(`log_param`/`log_metric`/`log_model`) does exactly this with a local,
serverless SQLite backend (`mlflow.db`), so the whole thing stays
reproducible from a clean clone with no external services to stand up.

## 3. Pipeline

Modular stages under `src/`, each independently runnable:

| Stage | Script | Does |
|---|---|---|
| Ingestion | `src/ingest.py` | Loads raw CSV, validates required columns |
| Cleaning | `src/clean.py` | Filters + builds `total_lift` target |
| Feature engineering | `src/build_features.py` | Builds v1/v2 feature sets, writes Parquet for Feast |
| Training | `src/train.py` | One feature version x one hyperparam config -> MLflow run |
| Experiments | `src/run_experiments.py` | Runs all 4 combinations, prints comparison |

`assigment 2.ipynb` is the exploratory notebook where this logic was
prototyped cell-by-cell; the scripts are the reproducible, "clean
environment" version of the same logic (Section 3's requirement).

## 4. Feature store: Feast

`feature_repo/` is a Feast repository: `feature_store.yaml` (local
provider, SQLite online store) + `features.py` (the `athlete_id` entity and
two `FeatureView`s). Training data is pulled via
`FeatureStore.get_historical_features()` — a point-in-time join against the
Parquet offline source — rather than read directly from a dataframe, so
features genuinely flow through the store rather than around it.

## 5. Feature versions

| | v1 | v2 |
|---|---|---|
| Features | `age, height, weight, gender, region` | v1 + `bmi` (derived) + `background, experience, schedule, howlong, eat` (self-reported training history) |
| Count | 5 | 11 |
| Feast view | `athlete_features_v1` | `athlete_features_v2` |

v2 is strictly additive over v1: same demographic base, plus a derived BMI
feature and the athlete's training-history survey responses.

## 6. Experiments

Same algorithm (`RandomForestRegressor`) across all 4 runs — 2 feature
versions x 2 hyperparameter configs, no AutoML:

| feature_version | n_estimators | max_depth | RMSE | R² |
|---|---|---|---|---|
| v2 | 300 | 16 | **152.38** | **0.707** |
| v2 | 100 | 8 | 157.19 | 0.688 |
| v1 | 100 | 8 | 169.62 | 0.637 |
| v1 | 300 | 16 | 173.54 | 0.620 |

**Takeaway:** the richer v2 feature set beats v1 by a wider margin than
more trees/depth alone buys within a version — feature engineering
mattered more than hyperparameter tuning here. v1 at 300/16 is *worse*
than 100/8, i.e. overfitting on a feature set too thin to support a deeper
forest.

Note: re-running `src/run_experiments.py` reproduces the same ranking and
comparable metric values, but not bit-identical RMSE to the notebook — the
notebook splits by a pre-computed shared `athlete_id` set, while
`train.py` splits directly on the retrieved feature dataframe. Both are
seeded (42), size-matched (80/20) splits; only the row-selection mechanism
differs.

**RMSE by run** (color = feature version, fixed across both charts):

![RMSE comparison across the 4 experiments](reports/figures/rmse_comparison.png)

**Predicted vs. actual** for the best model (v2, 300 trees, depth 16) on the
held-out test set — points hug the diagonal reasonably well, with the
model tending to compress extreme low/high total_lift values toward the
mean, typical of a random forest:

![Predicted vs actual total_lift for the best model](reports/figures/predicted_vs_actual.png)

## Setup & reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate   # do NOT create this inside an iCloud-synced folder
pip install -r requirements.txt

# 1-4: build the feature store
python src/ingest.py --raw athletes.csv --out data/ingested.csv
python src/clean.py --in-csv data/ingested.csv --out-csv data/clean.csv
python src/build_features.py --clean-csv data/clean.csv --out-dir feature_repo/data
cd feature_repo && feast apply && cd ..

# 5: run all 4 experiments, logged to MLflow
cd src && python run_experiments.py && cd ..

# view results
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Repo structure

```
assigment 2/
├── athletes.csv              # raw data
├── src/                      # modular pipeline stages
├── feature_repo/             # Feast repo (config, entity/view defs, data/)
├── mlflow.db                 # MLflow tracking store (SQLite)
├── assigment 2.ipynb         # exploratory notebook (prototype of src/ logic)
├── requirements.txt
└── README.md
```
