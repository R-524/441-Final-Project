"""Fill genres, SteamSpy user-voted tags, and playtime fields via appdetails."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "data" / "games_catalog.csv"
API_URL = "https://steamspy.com/api.php"
MIN_INTERVAL = 1.1


def fetch_details(appid: str) -> dict[str, Any]:
    url = f"{API_URL}?{urlencode({'request': 'appdetails', 'appid': appid})}"
    request = Request(url, headers={"User-Agent": "SteamGameRecommender/1.0 educational project"})
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict) and payload:
                return payload
            raise ValueError("SteamSpy returned no detail data")
        except HTTPError as error:
            delay = 30 if error.code == 429 else 5 * attempt
            if attempt == 3:
                raise RuntimeError(f"SteamSpy appdetails failed for AppID {appid}: HTTP {error.code}") from None
            print(f"AppID {appid}: HTTP {error.code}; retrying in {delay}s...")
            time.sleep(delay)
        except (URLError, TimeoutError, json.JSONDecodeError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"SteamSpy appdetails failed for AppID {appid}: {error}") from None
            delay = 5 * attempt
            print(f"AppID {appid}: {error}; retrying in {delay}s...")
            time.sleep(delay)
    return {}


def as_tag_list(tags: Any) -> str:
    if not isinstance(tags, dict) or not tags:
        return ""
    ordered = sorted(tags, key=lambda tag: (-to_int(tags[tag]), str(tag).lower()))
    return "|".join(str(tag) for tag in ordered)


def genre_list(value: Any) -> str:
    if isinstance(value, list):
        return "|".join(str(item) for item in value if item)
    return str(value or "").replace(", ", "|")


def to_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def update_row(row: dict[str, str], details: dict[str, Any]) -> bool:
    tags = as_tag_list(details.get("tags"))
    if tags:
        row["tags"] = tags
    genre = genre_list(details.get("genre"))
    if genre:
        row["genres"] = genre

    field_mapping = {
        "score_rank": "score_rank",
        "average_forever": "average_forever_minutes",
        "average_2weeks": "average_2weeks_minutes",
        "median_forever": "median_forever_minutes",
        "median_2weeks": "median_2weeks_minutes",
    }
    for source, target in field_mapping.items():
        value = details.get(source)
        if value not in (None, "", 0, "0"):
            if row.get(target) in (None, "", "0"):
                row[target] = str(value)

    for source, target in (("positive", "positive"), ("negative", "negative")):
        value = details.get(source)
        if value not in (None, "") and row.get(target) in (None, "", "0"):
            row[target] = str(value)

    positive = to_int(row.get("positive"))
    negative = to_int(row.get("negative"))
    if positive + negative:
        row["positive_pct"] = f"{100 * positive / (positive + negative):.2f}"
    if tags:
        row["tag_source"] = "SteamSpy community tags"
    if genre:
        row["genre_source"] = "SteamSpy"
    return bool(tags or genre)


def save_rows(rows: list[dict[str, str]], fields: list[str]) -> None:
    temp = CATALOG.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, CATALOG)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, help="Make at most this many detail requests.")
    group.add_argument("--all", action="store_true", help="Check all pending games (the default).")
    parser.add_argument("--refresh", action="store_true", help="Recheck previously enriched games, including missing tags.")
    args = parser.parse_args()
    if not CATALOG.exists():
        raise SystemExit(f"Catalog not found: {CATALOG}. Run collect_game_catalog.py first.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    with CATALOG.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for field in (
        "genres", "tags", "tag_source", "genre_source", "steamspy_checked_utc",
        "score_rank", "average_forever_minutes", "average_2weeks_minutes",
        "median_forever_minutes", "median_2weeks_minutes", "positive", "negative", "positive_pct",
    ):
        if field not in fields:
            fields.append(field)
    if not rows:
        raise SystemExit("Catalog contains no game rows.")

    filled = checked = 0
    last_request = time.time()
    try:
        for row in rows:
            has_tags = row.get("tags", "").strip() not in ("", "{}", "[]", "其他")
            has_genres = row.get("genres", "").strip() not in ("", "{}", "[]", "其他")
            fallback = row.get("tag_source", "").startswith(("genre fallback", "fallback ("))
            if not args.refresh and (
                row.get("steamspy_checked_utc") or (has_tags and has_genres and not fallback)
            ):
                continue
            if args.limit is not None and checked >= args.limit:
                break
            wait = MIN_INTERVAL - (time.time() - last_request)
            if wait > 0:
                time.sleep(wait)
            details = fetch_details(row["appid"])
            last_request = time.time()
            filled += int(update_row(row, details))
            row["steamspy_checked_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            checked += 1
            if checked % 10 == 0:
                save_rows(rows, fields)
                print(f"Checked {checked} games; found tags/genres for {filled}.")
    finally:
        # Progress belongs to the AppID row, so catalog reordering cannot skip games.
        save_rows(rows, fields)

    missing = sum(row.get("tags", "").strip() in ("", "{}", "[]", "其他") for row in rows)
    print(f"Done. Checked {checked} games in this run; tag/genre data found for {filled}.")
    print(f"Catalog rows without tags: {missing}. Use --refresh to retry checked games.")


if __name__ == "__main__":
    main()
