import argparse
import csv
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sqlite3
import time
import urllib.request
import urllib.parse
import urllib.error

from pathlib import Path
from datetime import datetime, timezone


# ==============================
# Configuration
# ==============================

ENDPOINT = (
    "https://api.steampowered.com/"
    "IUserReviewsService/GetAppReviews/v1/"
)

DATA_DIR = Path("data/steam_reviews")
CATALOG = Path("data/games_catalog.csv")

MAX_REVIEWS = 1000
PAGE_SIZE = 100
REQUEST_INTERVAL = 2.0


# ==============================
# Fetch one review page
# ==============================

def fetch_reviews(
    appid, cursor, page_size=PAGE_SIZE, date_range=None
):

    params = {
        "appid": int(appid),
        "filter": 1,
        "languages": ["all"],
        "review_type": 0,
        "purchase_type": 1,
        "num_per_page": page_size,
        "cursor": cursor
    }

    if date_range is not None:
        params["date_range_start"] = date_range[0]
        params["date_range_end"] = date_range[1]

    url = ENDPOINT + "?" + urllib.parse.urlencode({
        "input_json": json.dumps(params)
    })

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json"
        }
    )

    with urllib.request.urlopen(
        request, timeout=60
    ) as response:
        payload = json.load(response)

    data = payload.get("response", payload)

    if not isinstance(data.get("reviews"), list):
        raise ValueError("Invalid review response")

    return data


# ==============================
# Pseudonymize Steam user IDs
# ==============================

def anonymize(value, key):

    return hmac.new(
        key,
        str(value).encode("utf-8"),
        hashlib.sha256
    ).hexdigest()


# ==============================
# Main collection
# ==============================

def main():

    global DATA_DIR, MAX_REVIEWS

    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument(
        "--skip-appid",
        action="append",
        default=[]
    )
    parser.add_argument(
        "--window-v2",
        action="store_true"
    )
    args = parser.parse_args()

    original_dir = DATA_DIR
    date_range = None

    if args.window_v2:
        DATA_DIR = original_dir / "window_v2"
        MAX_REVIEWS = 4000

        date_range = (
            int(datetime(
                2026, 10, 1,
                tzinfo=timezone.utc
            ).timestamp()),
            int(datetime(
                2026, 12, 9,
                tzinfo=timezone.utc
            ).timestamp()) - 1
        )

    if args.games < 1:
        parser.error("--games must be positive")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve the original catalog snapshot
    frozen_catalog = DATA_DIR / "games_catalog.csv"
    frozen_sellers = DATA_DIR / "top_sellers.csv"

    if not frozen_catalog.exists():
        shutil.copy2(
            original_dir / "games_catalog.csv"
            if args.window_v2 else CATALOG,
            frozen_catalog
        )

    if not frozen_sellers.exists():
        shutil.copy2(
            original_dir / "top_sellers.csv"
            if args.window_v2
            else "data/top_sellers.csv",
            frozen_sellers
        )

    with frozen_catalog.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        games = list(csv.DictReader(f))

    if args.window_v2:
        selected = {
            "2186680",
            "1361210",
            "3065800"
        }

        games = [
            g for g in games
            if g["appid"] in selected
        ]

        assert len(games) == 3

    else:
        games = games[:args.games]

    # Keep a consistent local secret across runs
    key_path = DATA_DIR / ".user_key"
    db_path = DATA_DIR / "pilot.sqlite"

    if db_path.exists() and not key_path.exists():
        raise RuntimeError(
            "Existing database but missing user key"
        )

    if not key_path.exists() and args.window_v2:
        source_key = original_dir / ".user_key"
        assert source_key.exists()

        shutil.copy2(source_key, key_path)
        os.chmod(key_path, 0o600)

    if args.window_v2:
        assert key_path.read_bytes() == (
            original_dir / ".user_key"
        ).read_bytes()

    if not key_path.exists():
        key_path.write_bytes(secrets.token_bytes(32))
        os.chmod(key_path, 0o600)

    key = key_path.read_bytes()

    db = sqlite3.connect(db_path)

    db.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            user_id TEXT NOT NULL,
            appid TEXT NOT NULL,
            playtime_at_review INTEGER NOT NULL,
            timestamp_created INTEGER NOT NULL,
            timestamp_updated INTEGER,
            voted_up INTEGER NOT NULL,
            collected_utc TEXT NOT NULL,
            PRIMARY KEY (user_id, appid)
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS progress (
            appid TEXT PRIMARY KEY,
            cursor TEXT NOT NULL,
            fetched INTEGER NOT NULL,
            skipped INTEGER NOT NULL,
            status TEXT NOT NULL
        )
    """)

    db.commit()

    print("Games selected:", len(games))
    print("Maximum reviews per game:", MAX_REVIEWS)
    print("Database:", db_path)

    for i, game in enumerate(games, 1):

        appid = game["appid"]
        name = game["name"]

        if appid in args.skip_appid:
            print(f"Skipping {name} ({appid})")
            continue

        row = db.execute(
            """
            SELECT cursor, fetched, skipped, status
            FROM progress WHERE appid = ?
            """,
            (appid,)
        ).fetchone()

        cursor, fetched, skipped, status = (
            row if row else ("*", 0, 0, "pending")
        )

        print(f"\n[{i}/{len(games)}] {name}")

        if status in ("complete", "exhausted"):
            print("Already collected:", fetched)
            continue

        while fetched < MAX_REVIEWS:

            try:
                data = fetch_reviews(
                    appid,
                    cursor,
                    page_size=min(
                        PAGE_SIZE,
                        MAX_REVIEWS - fetched
                    ),
                    date_range=date_range
                )

                if date_range is not None:
                    for review in data["reviews"]:
                        created = review.get(
                            "timestamp_created", 0
                        )

                        if not (
                            date_range[0]
                            <= created
                            <= date_range[1]
                        ):
                            raise ValueError(
                                "Review outside date range"
                            )

            except urllib.error.HTTPError as e:
                print("HTTP error:", e.code)

                if e.code == 429:
                    print(
                        "Rate limited. Retry-After:",
                        e.headers.get("Retry-After")
                    )

                print("Progress saved. Collection stopped.")
                db.close()
                return

            except ValueError as e:
                if args.window_v2:
                    print("Invalid response:", e)
                    print("Progress retained; moving to next game.")
                    break

                print("Request failed:", e)
                db.close()
                return

            except (
                urllib.error.URLError,
                TimeoutError,
                ValueError
            ) as e:

                print("Request failed:", e)
                print("Progress saved. Collection stopped.")
                db.close()
                return

            reviews = data["reviews"]
            next_cursor = data.get("cursor")
            collected_utc = datetime.now(
                timezone.utc
            ).isoformat()

            with db:

                for review in reviews:

                    author = review.get("author", {})
                    steamid = author.get("steamid")
                    playtime = author.get(
                        "playtime_at_review"
                    )
                    created = review.get(
                        "timestamp_created"
                    )
                    updated = review.get(
                        "timestamp_updated"
                    )
                    voted_up = review.get("voted_up")

                    # Never invent missing labels
                    if (
                        not steamid
                        or type(playtime) is not int
                        or playtime < 0
                        or type(created) is not int
                        or created <= 0
                        or type(voted_up) is not bool
                    ):
                        skipped += 1
                        continue

                    user_id = anonymize(steamid, key)

                    db.execute("""
                        INSERT OR IGNORE INTO reviews
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        user_id,
                        appid,
                        playtime,
                        created,
                        updated,
                        int(voted_up),
                        collected_utc
                    ))

                fetched += len(reviews)

                if fetched >= MAX_REVIEWS:
                    status = "complete"

                elif not reviews:
                    status = "exhausted"

                elif not next_cursor:
                    status = "exhausted"

                elif next_cursor == cursor:
                    status = "cursor_stalled"

                else:
                    status = "in_progress"

                db.execute("""
                    INSERT OR REPLACE INTO progress
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    appid,
                    next_cursor or cursor,
                    fetched,
                    skipped,
                    status
                ))

            saved = db.execute(
                """
                SELECT COUNT(*) FROM reviews
                WHERE appid = ?
                """,
                (appid,)
            ).fetchone()[0]

            print(
                f"Fetched: {fetched} | "
                f"Saved: {saved} | "
                f"Skipped: {skipped} | "
                f"Status: {status}",
                flush=True
            )

            time.sleep(REQUEST_INTERVAL)

            if status != "in_progress":
                break

            cursor = next_cursor

    total = db.execute(
        "SELECT COUNT(*) FROM reviews"
    ).fetchone()[0]

    db.close()

    print("\nCollection finished.")
    print("Total saved reviews:", total)


if __name__ == "__main__":
    main()
