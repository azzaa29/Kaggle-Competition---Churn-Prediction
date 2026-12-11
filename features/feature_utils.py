"""Shared functions to build feature datasets.

The base (config, 12 features, target) is the same as feature_eng_base_12.ipynb:
if you change the base there, update it here too.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "data" / "features"

# ---------------------------------------------------------------- base config

OBSERVATION_START = pd.Timestamp("2018-10-01")
OBSERVATION_END = pd.Timestamp("2018-11-20")
HORIZON_DAYS = 10
WINDOW_DAYS = 14

HISTORICAL_CUTOFFS = pd.date_range("2018-10-15", "2018-10-31", freq="4D")
VALIDATION_CUTOFF = pd.Timestamp("2018-11-10")
TRAIN_CUTOFFS = HISTORICAL_CUTOFFS.union([VALIDATION_CUTOFF])
TEST_CUTOFF = OBSERVATION_END

CHURN_PAGE = "Cancellation Confirmation"

# Pages from the EDA that behave differently for churners
PAGE_FEATURES = {
    "thumbs_up": "Thumbs Up",
    "thumbs_down": "Thumbs Down",
    "ads": "Roll Advert",
    "downgrades": "Downgrade",
}

EVENT_COLUMNS = ["userId", "time", "page", "sessionId", "level", "registration"]

# Columns made by build_features: everything after them is an extra feature
BASE_COLUMNS = [
    "userId", "cutoff", "days_since_last_event", "level", "active_days_14d", "n_songs_14d",
    *[f"share_{name}_14d" for name in PAGE_FEATURES],
    *[f"share_{name}_all" for name in PAGE_FEATURES],
]


# ---------------------------------------------------------------- data

def load_events(split):
    """Clean events of 'train' or 'test', sorted by time (the base needs it)."""
    events = pd.read_parquet(CLEAN_DIR / f"{split}_clean.parquet", columns=EVENT_COLUMNS)
    return events.sort_values("time", kind="stable").reset_index(drop=True)


def days_between(cutoff, times):
    """Days from each time to the cutoff."""
    return (cutoff - times).dt.total_seconds() / 86400


# ---------------------------------------------------------------- base features (copy of feature_eng_base_12)

def build_features(events, cutoff):
    cutoff = pd.Timestamp(cutoff)
    window_start = cutoff - pd.Timedelta(days=WINDOW_DAYS)
    if window_start < OBSERVATION_START:
        raise ValueError("Not enough history for the 14-day window.")
    if cutoff > OBSERVATION_END:
        raise ValueError("Cutoff is after the end of the data.")

    # Only the past, and only users who haven't cancelled yet
    history = events[events["time"] < cutoff]
    cancelled_before = history.loc[history["page"] == CHURN_PAGE, "userId"].unique()
    history = history[~history["userId"].isin(cancelled_before)]

    # Events are sorted by time, so last() is the latest event of each user
    per_user = history.groupby("userId", observed=True).agg(
        last_event=("time", "max"),
        level=("level", "last"),
    )

    features = pd.DataFrame(index=per_user.index)
    features["cutoff"] = cutoff
    recency = (cutoff - per_user["last_event"]).dt.total_seconds() / 86400
    features["days_since_last_event"] = recency.clip(upper=WINDOW_DAYS)
    features["level"] = per_user["level"].astype(str)

    # Activity and page shares in the last 14 days
    recent = history[history["time"] >= window_start]
    active_days = recent.groupby("userId", observed=True)["time"].agg(lambda t: t.dt.normalize().nunique())
    page_counts = pd.crosstab(recent["userId"], recent["page"])
    n_events = page_counts.sum(axis=1)

    # Users with no recent events get 0 everywhere
    page_counts = page_counts.reindex(index=features.index, columns=["NextSong", *PAGE_FEATURES.values()], fill_value=0)
    n_events = n_events.reindex(features.index, fill_value=0)

    features["active_days_14d"] = active_days.reindex(features.index, fill_value=0)
    features["n_songs_14d"] = page_counts["NextSong"]

    # clip avoids dividing by 0 for inactive users (their share stays 0)
    denominator = n_events.clip(lower=1)
    for name, page in PAGE_FEATURES.items():
        features[f"share_{name}_14d"] = page_counts[page] / denominator

    # Same EDA signals on the whole history before the cutoff (less noisy than 14 days)
    all_counts = pd.crosstab(history["userId"], history["page"])
    all_counts = all_counts.reindex(index=features.index, columns=list(PAGE_FEATURES.values()), fill_value=0)
    n_events_all = history.groupby("userId", observed=True).size().reindex(features.index)
    for name, page in PAGE_FEATURES.items():
        features[f"share_{name}_all"] = all_counts[page] / n_events_all

    return features.reset_index()


def build_target(user_ids, cutoff, cancellation_times):
    cutoff = pd.Timestamp(cutoff)
    label_end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
    if label_end > OBSERVATION_END:
        raise ValueError("The 10-day label window goes past the end of the data.")

    user_cancellations = cancellation_times.reindex(user_ids)
    if (user_cancellations < cutoff).any():
        raise ValueError("Some users had already cancelled before the cutoff.")

    # NaT (never cancelled) gives False in both comparisons, so target 0
    target = (user_cancellations >= cutoff) & (user_cancellations < label_end)
    return target.astype("int8")


# ---------------------------------------------------------------- helpers for extra features
# Every extra feature is a function f(past, ids, cutoff) -> Series (or DataFrame) indexed by userId.

def days_since_page(past, ids, cutoff, page):
    """Days since the last visit to `page`, -1 if never visited."""
    last_visit = past.loc[past["page"] == page].groupby("userId")["time"].max()
    return days_between(cutoff, last_visit.reindex(ids)).fillna(-1)


def count_page(past, ids, cutoff, page, days):
    """Number of `page` events in the last `days` days."""
    recent = past.loc[(past["page"] == page) & (past["time"] >= cutoff - pd.Timedelta(days=days))]
    return recent.groupby("userId").size().reindex(ids, fill_value=0)


# ---------------------------------------------------------------- build and save

def build_snapshot(events, cutoff, extras):
    """12 base features + the extra features for one cutoff."""
    cutoff = pd.Timestamp(cutoff)
    snapshot = build_features(events, cutoff)
    past = events[events["time"] < cutoff]
    ids = snapshot["userId"]
    for name, func in extras.items():
        values = func(past, ids, cutoff)
        # A function can return one column (Series) or several at once (DataFrame)
        if isinstance(values, pd.Series):
            values = values.rename(name).to_frame()
        for column in values.columns:
            snapshot[column] = values[column].reindex(ids).to_numpy()
    return snapshot


def build_train(events, cutoffs, extras):
    """One snapshot per cutoff, with the target, stacked together."""
    cancellation_times = events[events["page"] == CHURN_PAGE].groupby("userId")["time"].min()
    snapshots = []
    for cutoff in sorted(cutoffs):
        snapshot = build_snapshot(events, cutoff, extras)
        snapshot["target"] = build_target(snapshot["userId"], cutoff, cancellation_times).to_numpy()
        snapshots.append(snapshot)
        print(f"{pd.Timestamp(cutoff).date()}: {len(snapshot):,} users, churn {snapshot['target'].mean():.2%}")
    return pd.concat(snapshots, ignore_index=True)


def check_dataset(train, test, test_events):
    feature_columns = [c for c in train.columns if c not in ["userId", "cutoff", "target"]]
    assert not train.duplicated(["userId", "cutoff"]).any(), "duplicated user/cutoff"
    assert train["target"].isin([0, 1]).all(), "target is not 0/1"
    assert list(train.columns.drop("target")) == list(test.columns), "train and test columns differ"
    assert train[feature_columns].notna().all().all(), "NaN in train"
    assert test[feature_columns].notna().all().all(), "NaN in test"
    assert set(test["userId"]) == set(test_events["userId"]), "missing test users"
    print(f"All checks passed: {len(feature_columns)} features")


def save_version(train, test, version):
    """Save train/test as a new version. Never overwrites an existing one."""
    train_path = OUTPUT_DIR / f"train_features_{version}.parquet"
    test_path = OUTPUT_DIR / f"test_features_{version}.parquet"
    if train_path.exists() or test_path.exists():
        raise FileExistsError(f"{version} already exists: choose another VERSION.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    print(f"saved {train_path.name} {train.shape}")
    print(f"saved {test_path.name} {test.shape}")
