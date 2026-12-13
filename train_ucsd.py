"""Train LR and RF on ucsd_training.csv with a user-level split; compare to simple baselines.

Development check only: these are UCSD proxy labels (held-out game played >= N hours
vs. unowned game), not the project's interest ratings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["content_pct", "content_score", "feature_overlap", "log_history_hours", "feature_count"]


def split_users(df: pd.DataFrame, seed: int) -> pd.Series:
    users = np.array(sorted(df.user_id.unique()))
    np.random.default_rng(seed).shuffle(users)
    n = len(users)
    split = {u: "train" for u in users[: int(0.7 * n)]}
    split.update({u: "val" for u in users[int(0.7 * n): int(0.85 * n)]})
    split.update({u: "test" for u in users[int(0.85 * n):]})
    return df.user_id.map(split)


def per_user_ndcg(df: pd.DataFrame, score: np.ndarray, k: int = 5) -> pd.Series:
    frame = df[["user_id", "label"]].assign(score=score)

    # A tied score block contributes its mean relevance at every occupied rank.
    frame["expected_gain"] = frame.groupby(["user_id", "score"]).label.transform("mean")

    def discounted_sum(ranked, gain):
        positions = ranked.groupby("user_id").cumcount()
        discounts = np.where(positions < k, 1 / np.log2(positions + 2), 0)
        return (ranked[gain] * discounts).groupby(ranked.user_id).sum()

    dcg = discounted_sum(frame.sort_values("score", ascending=False), "expected_gain")
    ideal = discounted_sum(frame.sort_values("label", ascending=False), "label")
    return dcg.div(ideal.where(ideal > 0)).fillna(0)


def bootstrap_diff(a: pd.Series, b: pd.Series, seed: int, reps: int = 2000):
    diff = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(reps)]
    return float(diff.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate(df, score, k):
    return {"roc_auc": roc_auc_score(df.label, score), "ap": average_precision_score(df.label, score),
            f"ndcg@{k}": float(per_user_ndcg(df, score, k).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ucsd/ucsd_training.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("results/ucsd/ucsd_results.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop", nargs="*", default=[], help="features to leave out (ablation)")
    args = parser.parse_args()

    print(f"Loading training rows from {args.data}...", flush=True)
    df = pd.read_csv(args.data, dtype={"user_id": str, "appid": str})
    df["split"] = split_users(df, args.seed)
    feats = [f for f in FEATURES if f not in args.drop]
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))

    lr_grid, rf_grid = {}, {}
    for c in (0.01, 0.1, 1.0, 10.0):
        print(f"Fitting logistic regression (C={c})...", flush=True)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        model.fit(train[feats], train.label)
        lr_grid[c] = roc_auc_score(val.label, model.predict_proba(val[feats])[:, 1])
    for depth in (4, 8, 12, 16):
        print(f"Fitting random forest (max_depth={depth})...", flush=True)
        model = RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=20,
                                       n_jobs=-1, random_state=args.seed)
        model.fit(train[feats], train.label)
        rf_grid[depth] = roc_auc_score(val.label, model.predict_proba(val[feats])[:, 1])
    best_c, best_depth = max(lr_grid, key=lr_grid.get), max(rf_grid, key=rf_grid.get)

    trainval = pd.concat([train, val])
    print("Refitting the selected models on training and validation users...", flush=True)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=1000)).fit(trainval[feats], trainval.label)
    rf = RandomForestClassifier(n_estimators=100, max_depth=best_depth, min_samples_leaf=20,
                                n_jobs=-1, random_state=args.seed).fit(trainval[feats], trainval.label)

    rng = np.random.default_rng(args.seed)
    scores = {
        "random": rng.random(len(test)),
        "content (rule)": test.content_score.to_numpy(),
        "logistic_regression": lr.predict_proba(test[feats])[:, 1],
        "random_forest": rf.predict_proba(test[feats])[:, 1],
    }
    print("Computing UCSD development metrics...", flush=True)
    results = {name: evaluate(test, s, args.k) for name, s in scores.items()}
    ndcg = {name: per_user_ndcg(test, s, args.k) for name, s in scores.items()}
    comparisons = {
        f"{a} - {b}": bootstrap_diff(ndcg[a], ndcg[b], args.seed)
        for a, b in [("logistic_regression", "content (rule)"), ("random_forest", "content (rule)"),
                     ("random_forest", "logistic_regression")]
    }
    report = {
        "features": feats, "users": {s: int(df[df.split == s].user_id.nunique()) for s in ("train", "val", "test")},
        "rows": {s: int((df.split == s).sum()) for s in ("train", "val", "test")},
        "val_auc_lr": lr_grid, "val_auc_rf": rf_grid, "chosen": {"lr_C": best_c, "rf_max_depth": best_depth},
        "test": results, f"ndcg@{args.k}_diff_mean_and_95ci": comparisons,
        "lr_coefficients": dict(zip(feats, lr[-1].coef_[0].round(4).tolist())),
        "rf_importance": dict(zip(feats, rf.feature_importances_.round(4).tolist())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
