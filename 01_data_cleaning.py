"""Clean the Kaggle event logs and keep the original files unchanged."""

import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = DATA_DIR / "clean"
DROP_COLUMNS = ["firstName", "lastName", "ts", "status", "method", "__index_level_0__"]


def clean_data(split):
    """Clean one dataset at a time to avoid holding train and test together."""
    df = pd.read_parquet(DATA_DIR / f"{split}.parquet")
    input_rows = len(df)
    input_users = set(df["userId"].unique())

    # Remove generated names, redundant columns and any saved row index.
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    # Filter anonymous traffic only in test. Keep train cancellations for labels.
    if split == "test":
        df = df.loc[df["auth"] == "Logged In"]

    # Missing song details are normal for events that are not song plays.
    df.to_parquet(OUTPUT_DIR / f"{split}_clean.parquet", index=False)
    output_users = set(df["userId"].unique())
    print(f"{split}: {input_rows:,} -> {len(df):,} events; {len(output_users):,} users")

    return {
        "input_rows": input_rows,
        "output_rows": len(df),
        "removed_rows": input_rows - len(df),
        "input_users": len(input_users),
        "output_users": len(output_users),
        "excluded_user_ids": sorted(input_users - output_users),
    }


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ["train", "test"]:
        report[split] = clean_data(split)

    report_path = OUTPUT_DIR / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
