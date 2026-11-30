"""Train and evaluate a small learned Steam recommender from rating sessions.

Each session must be created with prepare_ratings.py and exported after human
ratings are complete. Participants, rather than individual games, are split.
Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from recommend import game_features, popularity_scores, read_csv, score_games
from prepare_ratings import file_hash, SNAPSHOT_FILES

ROOT = Path(__file__).resolve().parent
FEATURE_NAMES = ("content_score", "popularity_score", "feature_overlap", "log_history_hours", "feature_count")


def read_sessions(sessions_dir: Path):
    sessions = []
    for session in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
        labels_path, manifest_path = session / "labels.csv", session / "manifest.json"
        if not labels_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot = session / "snapshot"
        for filename in SNAPSHOT_FILES:
            expected = manifest["snapshot_sha256"][filename]
            if file_hash(snapshot / filename) != expected:
                raise ValueError(f"{session.name}: frozen snapshot hash mismatch for {filename}")
        labels = read_csv(labels_path)
        if not labels:
            continue
        participant = manifest["participant_id"]
        split = manifest["split"]
        if any(row["user_id"] != participant or row["split"] != split for row in labels):
            raise ValueError(f"{session.name}: labels do not match manifest participant/split")
        sessions.append({"path": session, "participant": participant, "split": split,
                         "games": read_csv(snapshot / "games_catalog.csv"),
                         "history": read_csv(snapshot / "interactions.csv"),
                         "sellers": read_csv(snapshot / "top_sellers.csv"), "labels": labels})
    if not sessions:
        raise ValueError(f"No completed labels.csv sessions found under {sessions_dir}")
    participants = [s["participant"] for s in sessions]
    if len(set(participants)) != len(participants):
        raise ValueError("Each participant must have exactly one session and one split.")
    return sessions


def make_rows(sessions):
    rows = []
    for session in sessions:
        games = {g["appid"]: g for g in session["games"]}
        if len(games) != len(session["games"]):
            raise ValueError(f"{session['path'].name}: duplicate catalog AppIDs")
        history = [r for r in session["history"] if r["user_id"] == session["participant"]]
        if not history:
            raise ValueError(f"{session['path'].name}: participant history missing")
        content = score_games(history, list(games.values()))
        pop = popularity_scores(session["sellers"])
        owned = {r["appid"] for r in history}
        hours = sum(max(0.0, float(r.get("playtime_forever") or 0)) for r in history) / 60
        feature_set = set().union(*(set(game_features(games[r["appid"]])) for r in history if r["appid"] in games))
        candidates = []
        for label in session["labels"]:
            appid, rating = label["appid"], int(label["relevance"])
            if rating not in (0, 1, 2) or appid not in games or appid in owned:
                raise ValueError(f"{session['path'].name}: invalid rating or owned/missing candidate {appid}")
            feats = set(game_features(games[appid]))
            candidates.append({"participant": session["participant"], "split": session["split"],
                               "appid": appid, "label": rating,
                               "raw": [content.get(appid, 0.0), pop.get(appid, 0.0),
                                       len(feats & feature_set) / max(1, len(feats)),
                                       math.log1p(hours), math.log1p(len(feats))]})
        # Convert raw scores to within-user percentile features, keeping scores
        # comparable when history size and chart scale differ by participant.
        for j in (0, 1):
            ordered = sorted(range(len(candidates)), key=lambda i: (candidates[i]["raw"][j], candidates[i]["appid"]))
            n = len(ordered)
            i = 0
            while i < n:
                end = i + 1
                value = candidates[ordered[i]]["raw"][j]
                while end < n and candidates[ordered[end]]["raw"][j] == value:
                    end += 1
                percentile = ((i + end - 1) / 2) / max(1, n - 1)
                for pos in range(i, end):
                    candidates[ordered[pos]]["raw"][j] = percentile
                i = end
        rows.extend(candidates)
    return rows


def fit_softmax(rows, l2=0.01, epochs=1200, learning_rate=0.08):
    d, classes = len(FEATURE_NAMES), 3
    weights = [[0.0] * d for _ in range(classes)]
    bias = [0.0] * classes
    if not rows:
        raise ValueError("Cannot train without training labels")
    for epoch in range(epochs):
        grad_w = [[0.0] * d for _ in range(classes)]
        grad_b = [0.0] * classes
        for row in rows:
            x, y = row["raw"], row["label"]
            logits = [bias[c] + sum(weights[c][j] * x[j] for j in range(d)) for c in range(classes)]
            shift = max(logits)
            exps = [math.exp(v - shift) for v in logits]
            probs = [v / sum(exps) for v in exps]
            for c in range(classes):
                error = probs[c] - int(c == y)
                grad_b[c] += error
                for j in range(d):
                    grad_w[c][j] += error * x[j]
        rate = learning_rate / math.sqrt(1 + epoch / 100)
        scale = 1 / len(rows)
        for c in range(classes):
            bias[c] -= rate * grad_b[c] * scale
            for j in range(d):
                weights[c][j] -= rate * (grad_w[c][j] * scale + l2 * weights[c][j])
    return {"weights": weights, "bias": bias, "l2": l2, "features": list(FEATURE_NAMES)}


def predict(model, x):
    logits = [model["bias"][c] + sum(model["weights"][c][j] * x[j] for j in range(len(x))) for c in range(3)]
    shift = max(logits)
    e = [math.exp(v - shift) for v in logits]
    p = [v / sum(e) for v in e]
    return p[1] + 2 * p[2]


def ndcg(relevance, order, k):
    def dcg(vals):
        return sum((2**v - 1) / math.log2(i + 2) for i, v in enumerate(vals[:k]))
    actual = dcg([relevance[i] for i in order])
    ideal = dcg(sorted(relevance, reverse=True))
    return actual / ideal if ideal else 0.0


def user_metrics(rows, k):
    groups = defaultdict(list)
    for row in rows:
        groups[row["participant"]].append(row)
    result = {}
    for user, items in groups.items():
        if len(items) < k:
            raise ValueError(f"{user} has fewer than k={k} rated candidates")
        relevance = [r["label"] for r in items]
        methods = {
            "content": sorted(range(len(items)), key=lambda i: (-items[i]["raw"][0], items[i]["appid"])),
            "popularity": sorted(range(len(items)), key=lambda i: (-items[i]["raw"][1], items[i]["appid"])),
        }
        if "model_score" in items[0]:
            methods["softmax_logistic"] = sorted(range(len(items)), key=lambda i: (-items[i]["model_score"], items[i]["appid"]))
        result[user] = {}
        for name, order in methods.items():
            result[user][name] = {f"ndcg@{k}": ndcg(relevance, order, k),
                                  f"precision@{k}": sum(relevance[i] == 2 for i in order[:k]) / k}
    return result


def summarize(per_user, k, seed=42, reps=2000):
    methods = sorted(next(iter(per_user.values())))
    output = {}
    users = sorted(per_user)
    rng = random.Random(seed)
    for method in methods:
        metrics = {}
        for metric in (f"ndcg@{k}", f"precision@{k}"):
            vals = [per_user[u][method][metric] for u in users]
            entry = {"mean": statistics.mean(vals)}
            if len(vals) >= 2:
                samples = sorted(statistics.mean(rng.choices(vals, k=len(vals))) for _ in range(reps))
                entry["bootstrap_95pct_ci"] = [samples[int(.025 * reps)], samples[min(reps - 1, int(.975 * reps))]]
            else:
                entry["bootstrap_95pct_ci"] = None
            metrics[metric] = entry
        output[method] = metrics
    paired = {}
    reference = "softmax_logistic" if "softmax_logistic" in methods else methods[0]
    for baseline in methods:
        if baseline == reference:
            continue
        comparisons = {}
        for metric in (f"ndcg@{k}", f"precision@{k}"):
            differences = [per_user[u][reference][metric] - per_user[u][baseline][metric] for u in users]
            entry = {"mean_difference": statistics.mean(differences)}
            if len(differences) >= 2:
                samples = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(reps))
                entry["paired_bootstrap_95pct_ci"] = [samples[int(.025 * reps)], samples[min(reps - 1, int(.975 * reps))]]
            else:
                entry["paired_bootstrap_95pct_ci"] = None
            comparisons[f"{reference}_minus_{baseline}_{metric}"] = entry
        paired[baseline] = comparisons
    return {"metrics": output, "paired_differences": paired}


def run(sessions, k=5, l2_values=(0.001, 0.01, 0.1, 1.0)):
    rows = make_rows(sessions)
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    for split in ("train", "validation", "test"):
        if not by_split[split]:
            raise ValueError(f"Missing {split} participant labels")
    candidates = []
    for penalty in l2_values:
        model = fit_softmax(by_split["train"], penalty)
        val = [dict(r, model_score=predict(model, r["raw"])) for r in by_split["validation"]]
        perf = user_metrics(val, k)
        candidates.append((statistics.mean(v["softmax_logistic"][f"ndcg@{k}"] for v in perf.values()), penalty))
    best_l2 = max(candidates, key=lambda x: (x[0], -x[1]))[1]
    final = fit_softmax(by_split["train"] + by_split["validation"], best_l2)
    test = [dict(r, model_score=predict(final, r["raw"])) for r in by_split["test"]]
    report = {"description": "User-level held-out evaluation of Steam game interest ranking; not purchase prediction.",
              "split_users": {s: len({r["participant"] for r in data}) for s, data in by_split.items()},
              "split_judgments": {s: len(data) for s, data in by_split.items()},
              "selected_l2": best_l2, "validation_ndcg_by_l2": {str(p): score for score, p in candidates},
              "k": k, "test_metrics_user_bootstrap": summarize(user_metrics(test, k), k),
              "model": final}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-dir", type=Path, default=ROOT / "data/ratings")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/learned_model.json")
    args = parser.parse_args()
    try:
        report = run(read_sessions(args.sessions_dir), args.k)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        parser.error(str(e))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "model"}, indent=2))
    print(f"Saved model and report: {args.output}")


if __name__ == "__main__":
    main()
