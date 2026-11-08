"""Simple content-based recommender using game genres and playtime history."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INTERACTIONS_FILE = ROOT / "data" / "interactions.csv"
CATALOG_FILE = ROOT / "data" / "games_catalog.csv"
GAMES_FILE = ROOT / "data" / "games.csv"
TOP_SELLERS_FILE = ROOT / "data" / "top_sellers.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See README.md for the expected format.")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def score_games(
    interactions: list[dict[str, str]], games: list[dict[str, str]]
) -> dict[str, float]:
    """Score the catalog from one user's history; zero means no feature overlap."""
    game_by_id = {row["appid"]: row for row in games}
    profile: defaultdict[str, float] = defaultdict(float)
    feature_frequency: defaultdict[str, int] = defaultdict(int)
    for game in game_by_id.values():
        for feature in game_features(game):
            feature_frequency[feature] += 1

    # Older collection runs may have appended the same library more than once.
    history = {row["appid"]: row for row in interactions}
    for appid, interaction in history.items():
        metadata = game_by_id.get(appid)
        if not metadata:
            continue
        hours = float(interaction.get("playtime_forever") or 0) / 60.0
        if not math.isfinite(hours) or hours < 0:
            raise ValueError(f"Invalid playtime for AppID {appid}.")
        if hours == 0:
            continue
        for feature in game_features(metadata):
            profile[feature] += math.log1p(hours) / math.log1p(feature_frequency[feature] + 1)

    if not profile:
        raise ValueError("No usable metadata for played games. Run collect_game_catalog.py and enrich_game_tags.py.")
    return {
        appid: sum(profile[feature] for feature in game_features(game))
        for appid, game in game_by_id.items()
    }


def popularity_scores(sellers: list[dict[str, str]]) -> dict[str, float]:
    scores = {}
    for row in sellers:
        rank = int(row["rank"])
        if rank < 1:
            raise ValueError("Top Sellers ranks must be positive.")
        scores[row["appid"]] = 1.0 / rank
    return scores


def recommend(
    user_id: str, limit: int = 10, method: str = "content"
) -> list[tuple[dict[str, str], float]]:
    if limit < 1:
        raise ValueError("limit must be positive.")
    interactions = [r for r in read_csv(INTERACTIONS_FILE) if r["user_id"] == user_id]
    if not interactions:
        raise ValueError(f"No interactions found for user {user_id!r}.")
    games = read_csv(CATALOG_FILE if CATALOG_FILE.exists() else GAMES_FILE)
    if not games:
        raise ValueError("Catalog is empty. Run collect_steam_top_sellers.py first.")
    if method == "content":
        scores = score_games(interactions, games)
    elif method == "popularity":
        scores = popularity_scores(read_csv(TOP_SELLERS_FILE))
    else:
        raise ValueError(f"Unknown method: {method}")
    seen = {row["appid"] for row in interactions}
    unique_games = {game["appid"]: game for game in games}
    ranked = [
        (game, scores.get(appid, 0.0))
        for appid, game in unique_games.items()
        if appid not in seen and scores.get(appid, 0.0) > 0
    ]
    return sorted(ranked, key=lambda item: (-item[1], item[0]["appid"]))[:limit]


def split_features(value: str) -> list[str]:
    if value.strip() in {"{}", "[]", "其他"}:
        return []
    return [part.strip().lower() for part in value.replace(";", "|").split("|") if part.strip()]


def game_features(game: dict[str, str]) -> list[str]:
    return list(dict.fromkeys(
        split_features(game.get("genres", "")) + split_features(game.get("tags", ""))
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", help="SteamID used during collection; prompts if omitted.")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--method", choices=("content", "popularity"), default="content")
    args = parser.parse_args()
    user_id = args.user_id or input("SteamID (the same ID used during collection): ").strip()
    try:
        results = recommend(user_id, args.limit, args.method)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
    if not results:
        print("No recommendations yet. Add more candidate games and genre labels to data/games.csv.")
        return
    print("\nRecommended games:")
    sellers = {}
    if TOP_SELLERS_FILE.exists():
        sellers = {row["appid"]: row["rank"] for row in read_csv(TOP_SELLERS_FILE) if row.get("appid") and row.get("rank")}
    for rank, (game, score) in enumerate(results, 1):
        chart_rank = sellers.get(game["appid"])
        chart_label = f", Steam Top Sellers #{chart_rank}" if chart_rank else ", not in current Top Sellers snapshot"
        print(f"{rank:>2}. {game['name']} (AppID {game['appid']}, {args.method} score {score:.3f}{chart_label})")


if __name__ == "__main__":
    main()
