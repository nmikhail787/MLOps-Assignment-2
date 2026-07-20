"""Train + log a single experiment: one feature version x one hyperparameter
configuration, retrieved from the Feast feature store and logged to MLflow.

Run four times (two feature versions x two hyperparam configs) to reproduce
the assignment's required experiment matrix -- see run_experiments.py, which
does this for you and prints the comparison table.
"""

import argparse

import mlflow
import mlflow.sklearn
import pandas as pd
from feast import FeatureStore
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from build_features import FEATURES_V1, FEATURES_V2

CATEGORICAL_COLS = {
    "v1": ["gender", "region"],
    "v2": ["gender", "region", "background", "experience", "schedule", "howlong", "eat"],
}


def retrieve_training_data(repo_path: str, clean_csv: str, feature_version: str) -> pd.DataFrame:
    feature_cols = FEATURES_V1 if feature_version == "v1" else FEATURES_V2
    store = FeatureStore(repo_path=repo_path)

    clean = pd.read_csv(clean_csv)
    entity_df = clean[["athlete_id"]].copy()
    entity_df["event_timestamp"] = pd.Timestamp.now().normalize()
    entity_df["total_lift"] = clean["total_lift"]

    refs = [f"athlete_features_{feature_version}:{f}" for f in feature_cols]
    return store.get_historical_features(entity_df=entity_df, features=refs).to_df()


def build_pipeline(feature_cols, categorical_cols, n_estimators, max_depth, seed):
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_cols,
            ),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=-1
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def train_and_log(
    feature_version: str,
    n_estimators: int,
    max_depth: int,
    repo_path: str,
    clean_csv: str,
    seed: int = 42,
    test_size: float = 0.2,
) -> dict:
    feature_cols = FEATURES_V1 if feature_version == "v1" else FEATURES_V2
    categorical_cols = CATEGORICAL_COLS[feature_version]

    df = retrieve_training_data(repo_path, clean_csv, feature_version)
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed)

    pipeline = build_pipeline(feature_cols, categorical_cols, n_estimators, max_depth, seed)
    pipeline.fit(train_df[feature_cols], train_df["total_lift"])
    preds = pipeline.predict(test_df[feature_cols])

    rmse = mean_squared_error(test_df["total_lift"], preds) ** 0.5
    r2 = r2_score(test_df["total_lift"], preds)

    with mlflow.start_run(run_name=f"{feature_version}_n{n_estimators}_d{max_depth}"):
        mlflow.log_param("feature_version", feature_version)
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(pipeline, name="model", serialization_format="pickle")
        run_id = mlflow.active_run().info.run_id

    return {
        "feature_version": feature_version,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "rmse": rmse,
        "r2": r2,
        "run_id": run_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-version", required=True, choices=["v1", "v2"])
    parser.add_argument("--n-estimators", type=int, required=True)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--repo-path", default="feature_repo")
    parser.add_argument("--clean-csv", default="data/clean.csv")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment-name", default="athlete-total-lift")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    result = train_and_log(
        args.feature_version, args.n_estimators, args.max_depth,
        args.repo_path, args.clean_csv, args.seed,
    )
    print(result)


if __name__ == "__main__":
    main()
