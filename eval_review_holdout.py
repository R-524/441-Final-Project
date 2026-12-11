"""One-time holdout test of the original review task (positive vs. negative next review).

Follows the development protocol in CS441_Data_Handoff.md and
reproduce_development.py: features from recommend.py, models fit on the train
split only, hyperparameters already chosen on validation (LR C = 0.5 on
standardized features, RF max_depth = 4), threshold 0.5. The holdout is used
here for the first time; nothing is tuned on it.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from recommend import game_features, read_csv, score_games

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "steam_reviews"
DEV = DATA / "development"
FEATURES = ["content_score", "feature_overlap", "log_history_hours", "feature_count"]


def holdout_features(games: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    catalog = {g["appid"]: g for g in games}
    histories = defaultdict(list)
    for row in read_csv(DEV / "splits" / "holdout_test" / "histories.csv"):
        histories[row["user_id"]].append(row)
    x, y = [], []
    for target in read_csv(DEV / "splits" / "holdout_test" / "targets.csv"):
        history = histories[target["user_id"]]
        adapted = [{"appid": r["appid"], "playtime_forever": r["playtime_at_review"]} for r in history]
        history_features = {f for r in history for f in game_features(catalog[r["appid"]])}
        target_features = set(game_features(catalog[target["appid"]]))
        x.append([score_games(adapted, games).get(target["appid"], 0.0),
                  len(history_features & target_features) / len(target_features),
                  math.log1p(sum(float(r["playtime_at_review"]) for r in history) / 60),
                  math.log1p(len(target_features))])
        y.append(int(target["label"]))
    return np.array(x), np.array(y)


def metrics(y: np.ndarray, scores: np.ndarray, seed: int, classify: bool, reps: int = 5000) -> dict:
    result = {"roc_auc": float(roc_auc_score(y, scores)),
              "average_precision": float(average_precision_score(y, scores))}
    if classify:
        pred = (scores >= 0.5).astype(int)
        result.update(accuracy=float(accuracy_score(y, pred)),
                      balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                      predicted_positive=int(pred.sum()))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aucs = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], scores[idx]))
    result["roc_auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "review_holdout" / "results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    games = read_csv(DATA / "games_catalog.csv")
    train = read_csv(DEV / "features" / "train_features.csv")
    xt = np.array([[float(r[f]) for f in FEATURES] for r in train])
    yt = np.array([int(r["label"]) for r in train])
    xh, yh = holdout_features(games)

    scaler = StandardScaler().fit(xt)
    lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500,
                            random_state=args.seed).fit(scaler.transform(xt), yt)
    rf = RandomForestClassifier(n_estimators=100, max_depth=4, max_features=1 / 3,
                                random_state=args.seed).fit(xt, yt)

    scores = {
        "majority (always positive)": np.ones(len(yh)),
        "content score": xh[:, 0],
        "logistic_regression": lr.predict_proba(scaler.transform(xh))[:, 1],
        "random_forest": rf.predict_proba(xh)[:, 1],
    }
    results = {name: metrics(yh, s, args.seed, classify=name != "content score") for name, s in scores.items()}
    report = {"holdout": {"users": int(len(yh)), "positive": int(yh.sum()), "negative": int((1 - yh).sum())},
              "train_samples": int(len(yt)), "features": FEATURES,
              "models": {"logistic_regression": {"C": 0.5, "standardized": True},
                         "random_forest": {"n_estimators": 100, "max_depth": 4, "max_features": "1/3"}},
              "threshold": 0.5, "results": results,
              "note": "AUC interval: bootstrap resampling positives and negatives separately."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
