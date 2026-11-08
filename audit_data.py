"""Print aggregate data counts and metadata coverage before recommending games."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from recommend import game_features, read_csv

ROOT = Path(__file__).resolve().parent


def audit(games: list[dict[str, str]], interactions: list[dict[str, str]]) -> dict:
    catalog = {row["appid"]: row for row in games}
    unique = {(row["user_id"], row["appid"]): row for row in interactions}
    played = [row for row in unique.values() if float(row.get("playtime_forever") or 0) > 0]
    covered = sum(bool(game_features(catalog.get(row["appid"], {}))) for row in played)
    return {
        "catalog_rows": len(games),
        "unique_games": len(catalog),
        "duplicate_appids": len(games) - len(catalog),
        "games_without_features": sum(not game_features(game) for game in catalog.values()),
        "users": len({row["user_id"] for row in interactions}),
        "interaction_rows": len(interactions),
        "unique_user_game_pairs": len(unique),
        "duplicate_interactions": len(interactions) - len(unique),
        "played_pairs": len(played),
        "played_pairs_with_metadata": covered,
        "played_pair_metadata_coverage": covered / len(played) if played else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    try:
        games = read_csv(args.data_dir / "games_catalog.csv")
        history_path = args.data_dir / "interactions.csv"
        history = read_csv(history_path) if history_path.exists() else []
        print(json.dumps(audit(games, history), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
