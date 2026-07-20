"""Feature engineering stage.

Builds the two feature versions from cleaned athlete data and writes them
as Parquet files under ``feature_repo/data/`` -- the offline source Feast
reads from (see ``feature_repo/features.py`` for the entity/FeatureView
definitions). A synthetic constant ``event_timestamp`` is assigned since
these are not time-varying features and Feast requires one per row.

v1 -- raw demographics only: age, height, weight, gender, region.
v2 -- v1 + derived bmi + the athlete's self-reported training history
      (background, experience, schedule, howlong, eat).
"""

import argparse
import os

import pandas as pd

FEATURES_V1 = ["age", "height", "weight", "gender", "region"]
FEATURES_V2 = FEATURES_V1 + ["bmi", "background", "experience", "schedule", "howlong", "eat"]
KEY_COLS = ["athlete_id", "event_timestamp"]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = df.copy()
    data["event_timestamp"] = pd.Timestamp.now().normalize()
    data["bmi"] = (data["weight"] / (data["height"] ** 2)) * 703

    v1 = data[KEY_COLS + FEATURES_V1 + ["total_lift"]].reset_index(drop=True)
    v2 = data[KEY_COLS + FEATURES_V2 + ["total_lift"]].reset_index(drop=True)
    return v1, v2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-csv", required=True)
    parser.add_argument("--out-dir", required=True, help="feature_repo/data")
    args = parser.parse_args()

    df = pd.read_csv(args.clean_csv)
    v1, v2 = build_features(df)

    os.makedirs(args.out_dir, exist_ok=True)
    v1_path = os.path.join(args.out_dir, "athlete_features_v1.parquet")
    v2_path = os.path.join(args.out_dir, "athlete_features_v2.parquet")
    v1.to_parquet(v1_path, index=False)
    v2.to_parquet(v2_path, index=False)

    print(f"v1: {len(v1)} rows, {len(FEATURES_V1)} features -> {v1_path}")
    print(f"v2: {len(v2)} rows, {len(FEATURES_V2)} features -> {v2_path}")


if __name__ == "__main__":
    main()
