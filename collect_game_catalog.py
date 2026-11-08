"""Add owned games to the local catalog so they can contribute to user profiles."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def add_owned_games(catalog: Path, interactions: Path) -> int:
    fields = ["appid", "name", "genres", "tags"]
    rows = {}
    if catalog.exists():
        with catalog.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = list(dict.fromkeys(list(reader.fieldnames or []) + fields))
            rows = {row["appid"]: row for row in reader}
    added = 0
    with interactions.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            appid = row["appid"]
            if appid not in rows:
                rows[appid] = {"appid": appid, "name": row.get("name", "")}
                added += 1
    catalog.parent.mkdir(parents=True, exist_ok=True)
    temp = catalog.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    temp.replace(catalog)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/games_catalog.csv")
    parser.add_argument("--interactions", type=Path, default=ROOT / "data/interactions.csv")
    args = parser.parse_args()
    if not args.interactions.exists():
        parser.error("Collect a user library with collect_steam_data.py first.")
    added = add_owned_games(args.catalog, args.interactions)
    print(f"Added {added} owned games to {args.catalog}. Run enrich_game_tags.py to fetch missing labels.")


if __name__ == "__main__":
    main()
