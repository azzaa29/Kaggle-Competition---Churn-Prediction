# Shared functions for validation, model comparison and submission.
# Import them in the notebooks instead of copying them around.

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


VALID_CUTOFF = pd.Timestamp("2018-11-10")
HORIZON_DAYS = 10
VALID_SHARE = 0.3
SEEDS = [1, 2, 3, 4, 5]
META_COLUMNS = ["userId", "cutoff", "target"]
# Parameters of the final model, saved by the tuning in 02_model_search.ipynb
FINAL_PARAMS_PATH = Path(__file__).parent / "final_params.json"


def load_data(path):
    df = pd.read_parquet(path)
    # level is text: paid = 1, free = 0
    df["level"] = (df["level"] == "paid").astype(int)
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in META_COLUMNS]


def make_models():
    # New, untrained models at every call, so experiments never share a fitted model
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=4,
            class_weight="balanced",
            early_stopping=False,
            random_state=42,
        ),
    }


def make_hgb(params):
    # Gradient boosting with the given parameters, same fixed settings as the baseline
    return HistGradientBoostingClassifier(**params, class_weight="balanced", early_stopping=False, random_state=42)


def make_final_model():
    # The tuned gradient boosting chosen in 02_model_search.ipynb
    return make_hgb(json.loads(FINAL_PARAMS_PATH.read_text()))


def split_by_user(df, seed):
    # Validation users: a random 30% of the users alive at Nov 10
    rng = np.random.default_rng(seed)
    valid_pool = df.loc[df["cutoff"] == VALID_CUTOFF, "userId"].unique()
    n_valid = int(VALID_SHARE * len(valid_pool))
    valid_users = rng.choice(valid_pool, size=n_valid, replace=False)

    valid = df[(df["cutoff"] == VALID_CUTOFF) & df["userId"].isin(valid_users)]

    # Training cutoffs: the 10-day label window must end before Nov 10,
    # and none of the validation users can appear at any cutoff
    label_end = df["cutoff"] + pd.Timedelta(days=HORIZON_DAYS)
    train = df[(label_end <= VALID_CUTOFF) & ~df["userId"].isin(valid_users)]
    return train, valid


def best_threshold(y_true, proba):
    # Balanced accuracy for every threshold, keep the best one
    thresholds = np.arange(0.01, 0.99, 0.01)
    scores = [balanced_accuracy_score(y_true, proba >= t) for t in thresholds]
    best = int(np.argmax(scores))
    return thresholds[best], scores[best]


def evaluate(model, train, valid, features):
    model.fit(train[features], train["target"])
    proba = model.predict_proba(valid[features])[:, 1]
    threshold, bal_acc = best_threshold(valid["target"], proba)
    return {
        "auc": roc_auc_score(valid["target"], proba),
        "balanced_accuracy": bal_acc,
        "threshold": threshold,
        # Share of users flagged as churners, used to pick the test threshold
        "share": (proba >= threshold).mean(),
    }


def run_seeds(df, features, models=None, seeds=SEEDS):
    # Same procedure for every experiment: split by user, fit, best threshold
    if models is None:
        models = make_models()
    rows = []
    for seed in seeds:
        train, valid = split_by_user(df, seed)
        for name, model in models.items():
            scores = evaluate(model, train, valid, features)
            rows.append({"seed": seed, "model": name, **scores})
    return pd.DataFrame(rows)


def summarize(results):
    # Mean and spread across seeds for each model
    columns = ["auc", "balanced_accuracy", "share"]
    return results.groupby("model")[columns].agg(["mean", "std"]).round(3)


def compare(base, new):
    # Paired comparison: same seeds and models, difference seed by seed
    merged = base.merge(new, on=["seed", "model"], suffixes=("_base", "_new"))
    merged["diff"] = merged["balanced_accuracy_new"] - merged["balanced_accuracy_base"]
    table = merged.groupby("model")["diff"].agg(["mean", "min", "max"])
    table["wins_all_seeds"] = merged.groupby("model")["diff"].apply(lambda d: (d > 0).all())
    return table.round(3)


def make_submission(df, test, features, model, target_share, registry_path, output_path):
    # model: a new untrained model, or the name of one of make_models()
    if isinstance(model, str):
        model = make_models()[model]
    # Final model on all the training rows (all cutoffs, all users)
    model.fit(df[features], df["target"])
    proba = model.predict_proba(test[features])[:, 1]

    # Flag the same share of test users as in validation: the most at-risk ones
    test = test.copy()
    test_threshold = np.quantile(proba, 1 - target_share)
    test["target"] = (proba >= test_threshold).astype(int)

    # Every submission user: those without logged-in history (1261737) get 0
    registry = pd.read_parquet(registry_path)
    submission = registry[["userId"]].merge(test[["userId", "target"]], on="userId", how="left")
    submission["target"] = submission["target"].fillna(0).astype(int)
    submission = submission.rename(columns={"userId": "id"})

    assert len(submission) == len(registry)
    assert submission["id"].is_unique
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(f"{len(submission):,} rows, predicted churners: {submission['target'].mean():.1%}")
    return submission