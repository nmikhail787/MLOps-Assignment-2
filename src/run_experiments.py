"""Run the assignment's required experiment matrix: two feature versions x
two hyperparameter configurations (same algorithm throughout, no AutoML),
logging each to MLflow, then print a comparison table pulled back from the
MLflow tracking store.
"""

import argparse

import mlflow
import pandas as pd

from train import train_and_log

HYPERPARAM_CONFIGS = [
    {"n_estimators": 100, "max_depth": 8},
    {"n_estimators": 300, "max_depth": 16},
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-path", default="feature_repo")
    parser.add_argument("--clean-csv", default="data/clean.csv")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment-name", default="athlete-total-lift")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    results = []
    for feature_version in ["v1", "v2"]:
        for config in HYPERPARAM_CONFIGS:
            result = train_and_log(
                feature_version, config["n_estimators"], config["max_depth"],
                args.repo_path, args.clean_csv, args.seed,
            )
            print(result)
            results.append(result)

    results_df = pd.DataFrame(results).sort_values("rmse")
    print("\n=== Experiment comparison (best RMSE first) ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
