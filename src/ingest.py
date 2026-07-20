"""Raw data ingestion stage.

Loads the raw CrossFit Open athletes export and validates that the columns
the rest of the pipeline depends on are actually present, before anything
downstream touches it.
"""

import argparse
import sys

import pandas as pd

REQUIRED_COLUMNS = [
    "athlete_id", "region", "gender", "age", "height", "weight",
    "candj", "snatch", "deadlift", "backsq",
    "eat", "background", "experience", "schedule", "howlong",
]


def ingest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"Schema validation failed: missing required columns {missing}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = ingest(args.raw)
    df.to_csv(args.out, index=False)
    print(f"Ingested {len(df)} rows x {len(df.columns)} cols from {args.raw} -> {args.out}")


if __name__ == "__main__":
    main()
