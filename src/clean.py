"""Data cleaning stage.

Drops rows missing core demographics/lifts, filters sentinel and outlier
values, and normalizes the pipe-delimited survey fields. Adds
``total_lift = deadlift + candj + snatch + backsq``, the regression target
used by every downstream stage. See the assignment README for why this
target was chosen and why the four lift components are excluded from the
feature set (they'd leak the target).
"""

import argparse

import numpy as np
import pandas as pd

LIFT_COLS = ["deadlift", "candj", "snatch", "backsq"]
REQUIRED_COLS = [
    "age", "height", "weight", "gender", "region",
    "background", "experience", "schedule", "howlong", "eat",
    *LIFT_COLS,
]
SURVEY_COLS = ["eat", "background", "experience", "schedule", "howlong"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    data = df.dropna(subset=REQUIRED_COLS).copy()

    data = data[data["gender"] != "--"]
    data = data[data["age"] >= 18]
    data = data[(data["height"] > 48) & (data["height"] < 96)]
    data = data[data["weight"] < 1500]
    data = data[(data["candj"] > 0) & (data["candj"] <= 395)]
    data = data[(data["snatch"] > 0) & (data["snatch"] <= 496)]
    data = data[(data["backsq"] > 0) & (data["backsq"] <= 1069)]
    data = data[
        ((data["gender"] == "Male") & (data["deadlift"] <= 1105))
        | ((data["gender"] == "Female") & (data["deadlift"] <= 636))
    ]

    data[SURVEY_COLS] = data[SURVEY_COLS].replace({"Decline to answer|": np.nan})
    data = data.dropna(subset=SURVEY_COLS)

    data["athlete_id"] = data["athlete_id"].astype(int)
    assert data["athlete_id"].is_unique, "athlete_id must be unique for Feast entity keys"

    data["total_lift"] = data["deadlift"] + data["candj"] + data["snatch"] + data["backsq"]
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.in_csv, low_memory=False)
    cleaned = clean(df)
    cleaned.to_csv(args.out_csv, index=False)
    print(f"{len(df)} raw rows -> {len(cleaned)} clean rows ({len(cleaned) / len(df):.1%})")


if __name__ == "__main__":
    main()
