import csv
import json
import math
import hashlib

from pathlib import Path
from collections import defaultdict

import numpy as np

from recommend import (
    read_csv, game_features, score_games
)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score
)

root = Path(__file__).resolve().parent
data = root / "data/steam_reviews"
dev = data / "development"

features = [
    "content_score",
    "feature_overlap",
    "log_history_hours",
    "feature_count"
]

def read_json(path):
    return json.loads(path.read_text())

manifest = read_json(
    root / "package_manifest.json"
)

for name, expected in manifest["sha256"].items():
    actual = hashlib.sha256(
        (root / name).read_bytes()
    ).hexdigest()

    assert actual == expected, name

print("Package integrity: PASSED")

games = read_csv(
    data / "games_catalog.csv"
)

catalog = {
    game["appid"]: game
    for game in games
}

def load(split):

    histories = read_csv(
        dev / "splits" / split / "histories.csv"
    )

    targets = read_csv(
        dev / "splits" / split / "targets.csv"
    )

    frozen = read_csv(
        dev / "features" / f"{split}_features.csv"
    )

    by_user = defaultdict(list)

    for row in histories:
        by_user[row["user_id"]].append(row)

    assert len(targets) == len(frozen)

    for target, expected in zip(targets, frozen):

        uid = target["user_id"]
        appid = target["appid"]

        history = by_user[uid]

        assert all(
            int(r["timestamp"]) < int(target["timestamp"])
            and r["appid"] != appid
            for r in history
        )

        adapted = [
            {
                "user_id": uid,
                "appid": r["appid"],
                "playtime_forever": r["playtime_at_review"]
            }
            for r in history
        ]

        history_features = {
            f for r in history
            for f in game_features(catalog[r["appid"]])
        }

        target_features = set(
            game_features(catalog[appid])
        )

        calculated = [
            score_games(adapted, games).get(appid, 0.0),

            len(history_features & target_features)
            / len(target_features),

            math.log1p(
                sum(float(r["playtime_at_review"])
                    for r in history) / 60
            ),

            math.log1p(len(target_features))
        ]

        assert (
            uid, appid, target["label"]
        ) == (
            expected["user_id"],
            expected["appid"],
            expected["label"]
        )

        np.testing.assert_allclose(
            calculated,
            [float(expected[f]) for f in features],
            rtol=1e-12,
            atol=1e-12
        )

    print(split, "features reproduced:", len(frozen))

    X = np.array([
        [float(r[f]) for f in features]
        for r in frozen
    ])

    y = np.array([
        int(r["label"]) for r in frozen
    ])

    return X, y, set(by_user)

xt, yt, ut = load("train")
xv, yv, uv = load("validation")

assert not ut & uv

scaler = StandardScaler().fit(xt)

zt = scaler.transform(xt)
zv = scaler.transform(xv)

lr = read_json(
    dev / "experiments/logistic_validation.json"
)

rf = read_json(
    dev / "experiments/random_forest_validation.json"
)

def check(y, scores, expected):

    pred = (scores >= 0.5).astype(int)

    actual = {
        "accuracy": accuracy_score(y, pred),

        "balanced_accuracy":
            balanced_accuracy_score(y, pred),

        "roc_auc": roc_auc_score(y, scores),

        "average_precision":
            average_precision_score(y, scores)
    }

    for name, value in actual.items():
        np.testing.assert_allclose(
            value, expected[name],
            rtol=1e-9, atol=1e-9
        )

    return actual["roc_auc"]

for row in lr["logistic_regression_results"]:

    model = LogisticRegression(
        C=row["C"],
        penalty="l2",
        solver="lbfgs",
        max_iter=500,
        random_state=42
    ).fit(zt, yt)

    check(
        yt,
        model.predict_proba(zt)[:, 1],
        row["train"]
    )

    auc = check(
        yv,
        model.predict_proba(zv)[:, 1],
        row["validation"]
    )

    print("LR C =", row["C"], "AUC =", auc)

for row in rf["random_forest_results"]:

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=row["max_depth"],
        max_features=1/3,
        random_state=42
    ).fit(xt, yt)

    check(
        yt,
        model.predict_proba(xt)[:, 1],
        row["train"]
    )

    auc = check(
        yv,
        model.predict_proba(xv)[:, 1],
        row["validation"]
    )

    print(
        "RF depth =", row["max_depth"],
        "AUC =", auc
    )

print("ALL DEVELOPMENT REPRODUCTION CHECKS PASSED")
print("Holdout Test: NOT USED")
