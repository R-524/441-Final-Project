"""Fill genres, SteamSpy user-voted tags, and playtime fields via appdetails."""
from __future__ import annotations

import argparse
import csv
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
CHECKPOINT = ROOT / "data" / ".steamspy_enrich_checkpoint"
API_URL = "https://steamspy.com/api.php"
MIN_INTERVAL = 1.1
REMOVED_FIELDS = {
    "owners_estimate", "median_forever_minutes", "median_2weeks_minutes",
    "ccu", "discount_pct", "tag_votes",
}


def read_progress() -> tuple[int, float]:
    try:
        index, last_request = CHECKPOINT.read_text(encoding="utf-8").splitlines()[:2]
        return max(0, int(index)), float(last_request)
    except (OSError, ValueError):
        return 0, 0.0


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
        if target in REMOVED_FIELDS:
            continue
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
    group.add_argument("--limit", type=int, help="Enrich this many rows from the saved progress point, for a small preview.")
    group.add_argument("--all", action="store_true", help="Continue until every catalog row has been checked (this is now the default).")
    args = parser.parse_args()
    if not CATALOG.exists():
        raise SystemExit(f"Catalog not found: {CATALOG}. Run collect_game_catalog.py first.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    with CATALOG.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = [name for name in (reader.fieldnames or []) if name not in REMOVED_FIELDS]
        rows = list(reader)
    rows = [{name: value for name, value in row.items() if name not in REMOVED_FIELDS} for row in rows]
    if not rows:
        raise SystemExit("Catalog contains no game rows.")

    index, last_request = read_progress()
    stop_at = len(rows) if args.all or args.limit is None else min(len(rows), index + args.limit)
    filled = checked = 0

    while index < stop_at:
        batch_start = index
        batch_end = min(stop_at, batch_start + 10)
        while index < batch_end:
            row = rows[index]
            # Do not spend a request if the row already has usable tags.
            if row.get("tags", "").strip() and row["tags"].strip() != "{}":
                index += 1
                continue
            wait = MIN_INTERVAL - (time.time() - last_request)
            if wait > 0:
                time.sleep(wait)
            details = fetch_details(row["appid"])
            last_request = time.time()
            filled += int(update_row(row, details))
            checked += 1
            index += 1
            if checked % 25 == 0:
                print(f"Checked {checked} games; found tags/genres for {filled}.")

        save_rows(rows, fields)
        CHECKPOINT.write_text(f"{index}\n{last_request}", encoding="utf-8")
        print(f"Progress saved: {index}/{len(rows)} catalog rows checked.")

    remaining_without_tags = sum(
        not row.get("tags", "").strip() or row["tags"].strip() == "{}"
        for row in rows[:index]
    )
    print(f"Done. Checked {checked} games in this run; tag/genre data found for {filled}.")
    print(f"Rows checked so far that still have no tags: {remaining_without_tags}.")


if __name__ == "__main__":
    main()
