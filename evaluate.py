"""Compare content and popularity rankings on independently rated candidates."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from recommend import game_features, read_csv, score_candidate_set

ROOT = Path(__file__).resolve().parent


def ranking_metrics(relevance: list[int], k: int) -> dict[str, float]:
    if k < 1 or len(relevance) < k:
        raise ValueError("Each user needs at least k rated candidates.")
    if any(value not in (0, 1, 2) for value in relevance):
        raise ValueError("Relevance must be 0 (no), 1 (maybe), or 2 (yes).")

    def dcg(values: list[int]) -> float:
        return sum((2 ** value - 1) / math.log2(i + 2) for i, value in enumerate(values[:k]))

    ideal = dcg(sorted(relevance, reverse=True))
    return {
        f"ndcg@{k}": dcg(relevance) / ideal if ideal else 0.0,
        f"precision@{k}": sum(value == 2 for value in relevance[:k]) / k,
    }


def evaluate(
    games: list[dict[str, str]],
    interactions: list[dict[str, str]],
    sellers: list[dict[str, str]],
    labels: list[dict[str, str]],
    split: str = "test",
    k: int = 5,
) -> dict:
    catalog = {game["appid"]: game for game in games}
    if len(catalog) != len(games):
        raise ValueError("Catalog contains duplicate AppIDs.")
    histories = defaultdict(list)
    for row in interactions:
        histories[row["user_id"]].append(row)

    user_splits = {}
    pairs = set()
    judgments = defaultdict(dict)
    for row in labels:
        user, appid = row["user_id"], row["appid"]
        partition = row["split"]
        if partition not in ("train", "validation", "test"):
            raise ValueError("Label split must be train, validation, or test.")
        if user in user_splits and user_splits[user] != partition:
            raise ValueError("A user appears in multiple label splits.")
        user_splits[user] = partition
        if (user, appid) in pairs:
            raise ValueError("Duplicate user-game judgments found.")
        pairs.add((user, appid))
        relevance = int(row["relevance"])
        if relevance not in (0, 1, 2):
            raise ValueError("Relevance must be 0, 1, or 2; do not fill missing ratings with zero.")
        if partition == split:
            judgments[user][appid] = relevance
    if not judgments:
        raise ValueError(f"No labels for split {split!r}.")

    results = {"content": [], "popularity": []}
    recommended = {method: set() for method in results}
    candidate_pool = set()
    no_relevant = 0
    coverage = []
    for user, ratings in judgments.items():
        history = histories[user]
        if not history:
            raise ValueError("A rated user has no collected history.")
        if not set(ratings) <= catalog.keys():
            raise ValueError("A rated candidate is missing from the catalog.")
        if set(ratings) & {row["appid"] for row in history}:
            raise ValueError("Rated candidates must be unowned games, not games in the input history.")
        candidate_pool.update(ratings)
        no_relevant += int(not any(ratings.values()))
        played = {row["appid"] for row in history if float(row["playtime_forever"] or 0) > 0}
        coverage.append(sum(bool(game_features(catalog.get(appid, {}))) for appid in played) / len(played))
        candidate_ids = list(ratings)
        method_scores = {
            method: score_candidate_set(history, games, sellers, candidate_ids, method)
            for method in ("content", "popularity")
        }
        for method, scores in method_scores.items():
            # Include zero-score and unranked items so every model sees the same pool.
            ranked = sorted(ratings, key=lambda appid: (-scores.get(appid, 0.0), appid))
            results[method].append(ranking_metrics([ratings[appid] for appid in ranked], k))
            recommended[method].update(ranked[:k])

    return {
        "split": split,
        "users": len(judgments),
        "judgments": sum(map(len, judgments.values())),
        "users_without_relevant_candidates": no_relevant,
        "mean_played_game_metadata_coverage": mean(coverage),
        "methods": {
            method: {
                **{metric: mean(row[metric] for row in rows) for metric in rows[0]},
                "judged_pool_coverage": len(recommended[method]) / len(candidate_pool),
            }
            for method, rows in results.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    try:
        report = evaluate(
            read_csv(args.data_dir / "games_catalog.csv"),
            read_csv(args.data_dir / "interactions.csv"),
            read_csv(args.data_dir / "top_sellers.csv"),
            read_csv(args.labels), args.split, args.k,
        )
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
