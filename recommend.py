"""Simple content-based recommender using game genres and playtime history."""
from __future__ import annotations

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


def recommend(user_id: str, limit: int = 10) -> list[tuple[dict[str, str], float]]:
    interactions = [r for r in read_csv(INTERACTIONS_FILE) if r["user_id"] == user_id]
    # Prefer the collected catalog when it exists; keep the hand-made CSV as fallback.
    games = read_csv(CATALOG_FILE if CATALOG_FILE.exists() else GAMES_FILE)
    if not interactions:
        raise ValueError(f"No interactions found for user {user_id!r}.")

    game_by_id = {row["appid"]: row for row in games}
    profile: defaultdict[str, float] = defaultdict(float)
    seen: set[str] = set()

    # Tags add much more detail than broad genres; rare features get more weight.
    feature_frequency: defaultdict[str, int] = defaultdict(int)
    for game in games:
        for feature in game_features(game):
            feature_frequency[feature] += 1

    for interaction in interactions:
        appid = interaction["appid"]
        seen.add(appid)
        metadata = game_by_id.get(appid)
        if not metadata:
            continue
        hours = float(interaction.get("playtime_forever") or 0) / 60.0
        weight = math.log1p(hours)
        for feature in game_features(metadata):
            profile[feature] += weight / math.log1p(feature_frequency[feature] + 1)

    if not profile:
        raise ValueError("No genre or tag metadata matches this user's played games. Run enrich_game_tags.py.")

    ranked = []
    for game in games:
        if game["appid"] in seen:
            continue
        score = sum(profile[feature] for feature in game_features(game))
        if score > 0:
            ranked.append((game, score))
    # Select the best-matching K games, then show current chart entries in Top Sellers order.
    selected = sorted(ranked, key=lambda item: item[1], reverse=True)[:limit]
    if TOP_SELLERS_FILE.exists():
        sellers = read_csv(TOP_SELLERS_FILE)
        seller_rank = {row["appid"]: int(row["rank"]) for row in sellers if row.get("appid") and row.get("rank")}
        catalog_order = {game["appid"]: index for index, game in enumerate(games)}
        return sorted(
            selected,
            key=lambda item: (
                0 if item[0]["appid"] in seller_rank else 1,
                seller_rank.get(item[0]["appid"], catalog_order[item[0]["appid"]]),
            ),
        )
    return selected


def split_features(value: str) -> list[str]:
    if value.strip() in {"{}", "[]"}:
        return []
    return [part.strip().lower() for part in value.replace(";", "|").split("|") if part.strip()]


def game_features(game: dict[str, str]) -> list[str]:
    return list(dict.fromkeys(
        split_features(game.get("genres", "")) + split_features(game.get("tags", ""))
    ))


def main() -> None:
    user_id = input("SteamID (the same ID used during collection): ").strip()
    try:
        results = recommend(user_id)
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
        chart_label = f", Steam Top Sellers #{chart_rank}" if chart_rank else ", not in current Top Sellers 100"
        print(f"{rank:>2}. {game['name']} (AppID {game['appid']}, match {score:.3f}{chart_label})")


if __name__ == "__main__":
    main()
