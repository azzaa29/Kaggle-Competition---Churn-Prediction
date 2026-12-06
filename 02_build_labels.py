# Build the training labels with cutoff dates.
# For each cutoff we keep the users who are still alive at that date
# and label them 1 if they cancel in the next 10 days, 0 otherwise.

import pandas as pd


INPUT_PATH = "data/clean/train_clean.parquet"
OUTPUT_PATH = "data/clean/labels.parquet"

CUTOFFS = ["2018-10-15", "2018-10-25", "2018-11-05", "2018-11-10"]
HORIZON_DAYS = 10


def get_user_dates(df):
    # First event and cancellation time of each user, computed once for all cutoffs
    first_event = df.groupby("userId", observed=True)["time"].min()

    cancels = df[df["page"] == "Cancellation Confirmation"]
    cancel_time = cancels.groupby("userId", observed=True)["time"].min()

    users = pd.DataFrame({"first_event": first_event})
    users["cancel_time"] = cancel_time  # NaT for users who never cancel
    return users


def build_labels(users, cutoff):
    cutoff = pd.Timestamp(cutoff)
    window_end = cutoff + pd.Timedelta(days=HORIZON_DAYS)

    # Alive = seen before the cutoff and not cancelled yet (NaT < cutoff is False)
    seen_before = users["first_event"] < cutoff
    cancelled_before = users["cancel_time"] < cutoff
    alive = users[seen_before & ~cancelled_before]

    # Label = cancellation inside [cutoff, cutoff + 10 days)
    churn = (alive["cancel_time"] >= cutoff) & (alive["cancel_time"] < window_end)

    labels = pd.DataFrame({
        "userId": alive.index,
        "cutoff": cutoff,
        "label": churn.astype(int).values,
    })
    return labels


if __name__ == "__main__":
    # Only the columns needed for the labels, to save memory
    df = pd.read_parquet(INPUT_PATH, columns=["userId", "time", "page"])
    df["time"] = pd.to_datetime(df["time"])

    users = get_user_dates(df)

    all_labels = []
    for cutoff in CUTOFFS:
        labels = build_labels(users, cutoff)
        all_labels.append(labels)
        # Should match the table in the EDA summary
        print(f"{cutoff}: {len(labels):,} alive users, churn rate {labels['label'].mean():.1%}")

    result = pd.concat(all_labels, ignore_index=True)
    result.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(result):,} rows to {OUTPUT_PATH}")