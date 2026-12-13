"""Recommendation test built from our Steam review data; learned models trained on UCSD only.

For every review user whose target review is positive, the target game is hidden
among all catalog games the user has not reviewed. Each method ranks these
candidates from the user's earlier reviews; we report Hit@K, NDCG@K and MRR
(one relevant game per user, tie-aware expected values) and paired comparisons.

Logistic regression and random forest are trained and tuned on the UCSD rows
only, so none of the review users are seen before testing. Only scale-free
features are used (content_pct, feature_overlap, feature_count): the raw content
score depends on catalog size, and history hours are constant within a user.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_ucsd_training import percentiles
from recommend import game_features, read_csv, score_candidate_set
from train_ucsd import per_user_ndcg, split_users

ROOT = Path(__file__).resolve().parent
REVIEWS = ROOT / "data" / "steam_reviews"
SPLITS = REVIEWS / "development" / "splits"
FEATURES = ["content_pct", "feature_overlap", "feature_count"]
METHODS = ["random", "popularity", "content", "logistic_regression", "random_forest"]


def train_on_ucsd(path: Path, seed: int) -> tuple[dict, dict]:
    df = pd.read_csv(path, dtype={"user_id": str, "appid": str})
    df["split"] = split_users(df, seed)
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))

    def lr(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))

    def rf(depth):
        return RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=20,
                                      n_jobs=-1, random_state=seed)

    val_auc = {"lr": {}, "rf": {}}
    for c in (0.01, 0.1, 1.0, 10.0):
        val_auc["lr"][c] = roc_auc_score(val.label, lr(c).fit(train[FEATURES], train.label)
                                         .predict_proba(val[FEATURES])[:, 1])
    for depth in (4, 8, 12, 16):
        val_auc["rf"][depth] = roc_auc_score(val.label, rf(depth).fit(train[FEATURES], train.label)
                                             .predict_proba(val[FEATURES])[:, 1])
    best_c = max(val_auc["lr"], key=val_auc["lr"].get)
    best_depth = max(val_auc["rf"], key=val_auc["rf"].get)

    trainval = pd.concat([train, val])
    models = {"logistic_regression": lr(best_c).fit(trainval[FEATURES], trainval.label),
              "random_forest": rf(best_depth).fit(trainval[FEATURES], trainval.label)}
    ucsd_test = {name: float(per_user_ndcg(test, m.predict_proba(test[FEATURES])[:, 1]).mean())
                 for name, m in models.items()}
    ucsd_test["content"] = float(per_user_ndcg(test, test.content_score.to_numpy()).mean())
    info = {"ucsd_users": {s: int(df[df.split == s].user_id.nunique()) for s in ("train", "val", "test")},
            "val_auc": val_auc, "chosen": {"lr_C": best_c, "rf_max_depth": best_depth},
            "ucsd_test_ndcg@5": ucsd_test}
    return models, info


def review_candidates() -> pd.DataFrame:
    catalog = read_csv(REVIEWS / "games_catalog.csv")
    features = {g["appid"]: set(game_features(g)) for g in catalog}
    sellers = read_csv(REVIEWS / "top_sellers.csv")
    rows = []
    for split in ("train", "validation", "holdout_test"):
        if not (SPLITS / split / "targets.csv").exists():
            continue
        histories = read_csv(SPLITS / split / "histories.csv")
        for target in read_csv(SPLITS / split / "targets.csv"):
            if target["label"] != "1":
                continue
            history = [{"appid": r["appid"], "playtime_forever": r["playtime_at_review"]}
                       for r in histories if r["user_id"] == target["user_id"]]
            seen = {r["appid"] for r in history}
            history_features = set().union(*(features[a] for a in seen))
            candidate_appids = [appid for appid in features if appid not in seen]
            content = score_candidate_set(history, catalog, sellers, candidate_appids, "content")
            popularity = score_candidate_set(history, catalog, sellers, candidate_appids, "popularity")
            user_rows = [{
                "user_id": target["user_id"], "split": split, "appid": appid,
                "relevant": int(appid == target["appid"]),
                "content": content[appid], "popularity": popularity[appid],
                "feature_overlap": len(history_features & features[appid]) / len(features[appid]),
                "feature_count": math.log1p(len(features[appid])),
            } for appid in candidate_appids]
            for row, pct in zip(user_rows, percentiles([r["content"] for r in user_rows])):
                row["content_pct"] = pct
            rows.extend(user_rows)
    return pd.DataFrame(rows)


def target_metrics(scores: np.ndarray, relevant: np.ndarray, k: int) -> dict:
    target = scores[relevant == 1][0]
    above, tied = int((scores > target).sum()), int((scores == target).sum())
    ranks = np.arange(above + 1, above + tied + 1)
    return {f"hit@{k}": float((ranks <= k).mean()),
            f"ndcg@{k}": float(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0).mean()),
            "mrr": float((1 / ranks).mean())}


def random_metrics(n: int, k: int) -> dict:
    ranks = np.arange(1, n + 1)
    return {f"hit@{k}": min(k, n) / n,
            f"ndcg@{k}": float(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0).mean()),
            "mrr": float((1 / ranks).mean())}


def compare(a: pd.Series, b: pd.Series, seed: int, reps: int = 5000) -> dict:
    diff = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (reps, len(diff)))].mean(axis=1)
    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return {"mean_diff": float(diff.mean()), "ci95": [float(np.percentile(means, 2.5)),
                                                      float(np.percentile(means, 97.5))],
            "wilcoxon_p": p, "users_better": int((diff > 0).sum()), "users_worse": int((diff < 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ucsd", type=Path, default=ROOT / "data" / "ucsd" / "ucsd_training.csv.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "review_ranking")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models, training = train_on_ucsd(args.ucsd, args.seed)
    cands = review_candidates()
    for name, model in models.items():
        cands[name] = model.predict_proba(cands[FEATURES])[:, 1]

    per_user = []
    for (user, split), group in cands.groupby(["user_id", "split"], sort=True):
        relevant = group.relevant.to_numpy()
        row = {"user_id": user, "split": split, "candidates": len(group),
               "target_appid": group.appid[group.relevant == 1].iloc[0]}
        for method in METHODS:
            metrics = (random_metrics(len(group), args.k) if method == "random"
                       else target_metrics(group[method].to_numpy(), relevant, args.k))
            row.update({f"{method}_{m}": v for m, v in metrics.items()})
        per_user.append(row)
    per_user = pd.DataFrame(per_user)

    ndcg = f"ndcg@{args.k}"
    pairs = [("content", "popularity"), ("logistic_regression", "popularity"), ("random_forest", "popularity"),
             ("logistic_regression", "content"), ("random_forest", "content"),
             ("random_forest", "logistic_regression"), ("popularity", "random"), ("content", "random")]

    def summarize(users: pd.DataFrame) -> dict:
        return {
            "users": len(users),
            "test": {m: {metric: float(users[f"{m}_{metric}"].mean()) for metric in (f"hit@{args.k}", ndcg, "mrr")}
                     for m in METHODS},
            f"paired_{ndcg}": {f"{a} - {b}": compare(users[f"{a}_{ndcg}"], users[f"{b}_{ndcg}"], args.seed)
                               for a, b in pairs},
        }

    groups = {"all": per_user}
    if (per_user.split == "holdout_test").any():
        groups["holdout_only"] = per_user[per_user.split == "holdout_test"]
    report = {
        "test_set": {"users": len(per_user), "by_split": per_user.split.value_counts().to_dict(),
                     "candidates_per_user": per_user.candidates.value_counts().sort_index().to_dict(),
                     "target_games": int(per_user.target_appid.nunique())},
        "features": FEATURES, "training": training,
        "results": {name: summarize(users) for name, users in groups.items()},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    per_user.drop(columns="user_id").to_csv(args.output_dir / "per_user.csv", index=False)
    cands[["user_id", "split", "appid", "relevant", *FEATURES]].to_csv(
        args.output_dir / "test_candidates.csv", index=False)

    for name, result in report["results"].items():
        print(f"\n== {name} ({result['users']} users)")
        print(f"{'method':22s} {'hit@' + str(args.k):>7s} {ndcg:>7s} {'mrr':>7s}")
        for m, v in result["test"].items():
            print(f"{m:22s} {v[f'hit@{args.k}']:7.3f} {v[ndcg]:7.3f} {v['mrr']:7.3f}")
        for pair, c in result[f"paired_{ndcg}"].items():
            print(f"{pair:42s} {c['mean_diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] p={c['wilcoxon_p']:.3g}")


if __name__ == "__main__":
    main()
