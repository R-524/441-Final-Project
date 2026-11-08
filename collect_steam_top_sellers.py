"""Fetch Steam's paginated Top Sellers search results and save ranks with names."""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "top_sellers.csv"
CATALOG = ROOT / "data" / "games_catalog.csv"
SEARCH_URL = "https://store.steampowered.com/search/results/"
STEAMSPY_URL = "https://steamspy.com/api.php"
STORE_APP_URL = "https://store.steampowered.com/app/{appid}/"
STORE_DETAILS_URL = "https://store.steampowered.com/api/appdetails/"
STEAMSPY_MIN_INTERVAL = 1.1


def catalog_metadata() -> dict[str, dict[str, str]]:
    if not CATALOG.exists():
        return {}
    with CATALOG.open(newline="", encoding="utf-8-sig") as handle:
        return {row.get("appid", ""): row for row in csv.DictReader(handle) if row.get("appid")}


def saved_metadata() -> dict[str, dict[str, str]]:
    """Reuse tag data from a previous run so restarting doesn't repeat requests."""
    if not OUTPUT.exists():
        return {}
    with OUTPUT.open(newline="", encoding="utf-8-sig") as handle:
        return {row.get("appid", ""): row for row in csv.DictReader(handle) if row.get("appid")}


def steamspy_tags(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return ""
    try:
        ordered = sorted(value, key=lambda tag: (-int(value[tag] or 0), str(tag).lower()))
    except (TypeError, ValueError):
        ordered = sorted(value, key=lambda tag: str(tag).lower())
    return "|".join(str(tag) for tag in ordered)


def steamspy_genres(value: Any) -> str:
    if isinstance(value, list):
        return "|".join(str(item) for item in value if item)
    return str(value or "").replace(", ", "|")


class PopularTagParser(HTMLParser):
    """Read the store page's `Popular user-defined tags` section."""

    def __init__(self) -> None:
        super().__init__()
        self.in_container = False
        self.container_depth = 0
        self.in_tag_link = False
        self.tag_text = ""
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        classes = set((attrs_dict.get("class") or "").split())
        if tag == "div" and not self.in_container and {"glance_tags", "popular_tags"}.issubset(classes):
            self.in_container = True
            self.container_depth = 1
            return
        if self.in_container and tag == "div":
            self.container_depth += 1
        if self.in_container and tag == "a" and "app_tag" in classes:
            self.in_tag_link = True
            self.tag_text = ""

    def handle_data(self, data: str) -> None:
        if self.in_tag_link:
            self.tag_text += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.in_tag_link:
            label = " ".join(self.tag_text.split())
            if label and label not in self.tags:
                self.tags.append(label)
            self.in_tag_link = False
        elif tag == "div" and self.in_container:
            self.container_depth -= 1
            if self.container_depth <= 0:
                self.in_container = False


def fetch_store_popular_tags(appid: str, country: str, language: str) -> str:
    """Fallback to the same popular user-defined tags displayed on Steam pages."""
    params = urlencode({"cc": country.lower(), "l": language})
    url = STORE_APP_URL.format(appid=appid) + "?" + params
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 SteamGameRecommender/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            html = response.read().decode("utf-8", errors="replace")
    except (HTTPError, URLError, TimeoutError) as error:
        print(f"AppID {appid}: Steam store tags unavailable ({error}).")
        return ""
    parser = PopularTagParser()
    parser.feed(html)
    return "|".join(parser.tags)


def fetch_store_genres(appid: str, country: str, language: str) -> tuple[str, str]:
    """Read Steam's official `genres` and `categories` fields from appdetails."""
    params = urlencode({"appids": appid, "cc": country.lower(), "l": language})
    request = Request(
        STORE_DETAILS_URL + "?" + params,
        headers={"User-Agent": "SteamGameRecommender/1.0"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        app = payload.get(appid, {})
        data = app.get("data", {}) if isinstance(app, dict) and app.get("success") else {}
        genres = "|".join(
            item.get("description", "") for item in (data.get("genres") or [])
            if isinstance(item, dict) and item.get("description")
        )
        categories = "|".join(
            item.get("description", "") for item in (data.get("categories") or [])
            if isinstance(item, dict) and item.get("description")
        )
        return genres, categories
    except (HTTPError, URLError, TimeoutError, ValueError) as error:
        print(f"AppID {appid}: Steam genres unavailable ({error}).")
        return "", ""


def fetch_steamspy_details(appid: str) -> dict[str, Any]:
    """Fetch community tags and genres for one game, with a few polite retries."""
    url = f"{STEAMSPY_URL}?{urlencode({'request': 'appdetails', 'appid': appid})}"
    request = Request(url, headers={"User-Agent": "SteamGameRecommender/1.0 educational project"})
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict):
                return payload
            raise ValueError("SteamSpy returned an unexpected response")
        except HTTPError as error:
            if attempt == 3:
                raise RuntimeError(f"SteamSpy failed for AppID {appid}: HTTP {error.code}") from None
            delay = 30 if error.code == 429 else 5 * attempt
        except (URLError, TimeoutError, ValueError, json.JSONDecodeError) as error:
            if attempt == 3:
                raise RuntimeError(f"SteamSpy failed for AppID {appid}: {error}") from None
            delay = 5 * attempt
        print(f"AppID {appid}: tag request failed; retrying in {delay}s...")
        time.sleep(delay)
    return {}


def save_games(games: list[dict[str, str]], country: str, snapshot: str) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "appid", "name", "genres", "categories", "genre_source", "tags", "tag_source", "country", "snapshot_utc"]
    temp = OUTPUT.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for game in games:
            writer.writerow({**game, "country": country.upper(), "snapshot_utc": snapshot})
    temp.replace(OUTPUT)


class SearchResultsParser(HTMLParser):
    """Extract games from Steam's `results_html` while preserving rank order."""

    def __init__(self) -> None:
        super().__init__()
        self.games: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None
        self.in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        classes = (attrs_dict.get("class") or "").split()
        if tag == "a" and "search_result_row" in classes:
            ids = re.findall(r"\d+", attrs_dict.get("data-ds-appid") or "")
            appid = ids[0] if ids else ""
            self.current = {"appid": appid, "name": ""} if appid else None
        elif self.current and tag == "span" and "title" in classes:
            self.in_title = True

    def handle_data(self, data: str) -> None:
        if self.current is not None and self.in_title:
            self.current["name"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "span":
            self.in_title = False
        elif tag == "a" and self.current is not None:
            self.current["name"] = unescape(self.current["name"]).strip()
            if self.current["appid"] and self.current["name"]:
                self.games.append(self.current)
            self.current = None


def fetch_top_sellers(country: str, limit: int, page_size: int) -> list[dict[str, str]]:
    games: list[dict[str, str]] = []
    seen: set[str] = set()
    start = 0
    while len(games) < limit:
        count = min(page_size, limit - len(games))
        params = {
            "query": "",
            "start": str(start),
            "count": str(count),
            "dynamic_data": "",
            "sort_by": "_ASC",
            "snr": "1_7_7_topsellers_7",
            "filter": "topsellers",
            "category1": "998",  # games, excluding DLC/software/hardware
            "ignore_preferences": "1",
            "infinite": "1",
            "json": "1",
            "cc": country.lower(),
            "l": "english",
        }
        request = Request(SEARCH_URL + "?" + urlencode(params), headers={"User-Agent": "Mozilla/5.0 SteamGameRecommender/1.0"})
        try:
            with urlopen(request, timeout=40) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, ValueError) as error:
            raise RuntimeError(
                "Steam's paginated Top Sellers search failed; no partial ranks were saved. "
                f"Details: {error}"
            ) from None

        parser = SearchResultsParser()
        parser.feed(payload.get("results_html", ""))
        page = parser.games
        if not page:
            raise RuntimeError(
                "Steam returned no named games on this search page. The response format or filter may have changed; "
                "no partial ranks were saved."
            )
        for game in page:
            if game["appid"] not in seen:
                seen.add(game["appid"])
                games.append(game)
        start += int(payload.get("pagesize") or len(page))
        if len(page) < count:
            break

    # Attach exact rank positions in the returned Steam chart order.
    return [{**game, "rank": str(rank)} for rank, game in enumerate(games[:limit], 1)]


def reorder_catalog(games: list[dict[str, str]]) -> int:
    fields, rows = [], []
    if CATALOG.exists():
        with CATALOG.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
    for field in ("appid", "name", "genres", "categories", "tags", "genre_source", "tag_source"):
        if field not in fields:
            fields.append(field)
    ranks = {game["appid"]: int(game["rank"]) for game in games}
    rows_by_id = {row["appid"]: row for row in rows if row.get("appid")}
    rows = list(rows_by_id.values())
    for game in games:
        row = rows_by_id.get(game["appid"])
        if row is None:
            row = {field: "" for field in fields}
            row.update({"appid": game["appid"], "name": game["name"]})
            rows.append(row)
            rows_by_id[game["appid"]] = row
        row["name"] = row.get("name") or game["name"]
        for field, source in (("genres", "genre_source"), ("tags", "tag_source")):
            if game.get(field) and game[field] not in ("{}", "[]", "其他"):
                row[field] = game[field]
                row[source] = game.get(source, "")
        if game.get("categories"):
            row["categories"] = game["categories"]
    original_position = {row.get("appid", ""): index for index, row in enumerate(rows)}
    rows.sort(key=lambda row: (
        0 if row.get("appid", "") in ranks else 1,
        ranks.get(row.get("appid", ""), original_position.get(row.get("appid", ""), 0)),
    ))
    CATALOG.parent.mkdir(parents=True, exist_ok=True)
    temp = CATALOG.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(CATALOG)
    return sum(row.get("appid", "") in ranks for row in rows)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--country", default="US", help="Two-letter Steam store country code (default: US).")
    cli.add_argument("--language", default="english", help="Steam store tag language (default: english).")
    cli.add_argument("--refresh-metadata", action="store_true", help="Ignore cached labels, for example after changing language.")
    cli.add_argument("--limit", type=int, default=1000, help="Number of ranked sellers to request (default: 1000).")
    cli.add_argument("--page-size", type=int, default=100, help="Games requested per API page (default: 100).")
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z]{2}", args.country):
        cli.error("--country must be a two-letter country code, such as US or CN")
    if args.limit < 1 or args.page_size < 1:
        cli.error("--limit and --page-size must be positive integers")

    games = fetch_top_sellers(args.country, args.limit, args.page_size)
    snapshot = datetime.now(timezone.utc).isoformat(timespec="seconds")
    catalog = {} if args.refresh_metadata else catalog_metadata()
    previous = {} if args.refresh_metadata else saved_metadata()
    for game in games:
        old = previous.get(game["appid"], {})
        catalog_row = catalog.get(game["appid"], {})
        game["name"] = game.get("name") or catalog_row.get("name", "")
        if not game["name"]:
            raise RuntimeError(f"Steam returned no game name for AppID {game['appid']}; refusing to save a blank name.")
        game["genres"] = old.get("genres") or catalog_row.get("genres", "")
        game["categories"] = old.get("categories") or catalog_row.get("categories", "")
        game["genre_source"] = old.get("genre_source", "") or (
            "cached catalog genres (source unknown)" if game["genres"] else ""
        )
        old_tags = old.get("tags", "")
        catalog_tags = catalog_row.get("tags", "")
        if old_tags in ("", "{}"):
            old_tags = catalog_tags
        game["tags"] = old_tags
        game["tag_source"] = old.get("tag_source", "") or (
            "cached catalog tags (source unknown)" if old_tags else ""
        )

    # SteamSpy appdetails is rate-limited. Save small batches so an interruption
    # can be resumed by rerunning this same script without repeating completed work.
    last_request = 0.0
    newly_checked = steamspy_tag_count = store_tag_count = 0

    def wait_for_request() -> None:
        nonlocal last_request
        delay = STEAMSPY_MIN_INTERVAL - (time.time() - last_request)
        if delay > 0:
            time.sleep(delay)

    for game in games:
        source = game.get("tag_source", "")
        fallback_tags = source.startswith(("genre fallback", "fallback ("))
        needs_tags = not game["tags"].strip() or game["tags"].strip() == "{}" or fallback_tags
        needs_genres = not game["genres"].strip() or game["genres"].strip() == "{}"
        if not needs_tags and not needs_genres:
            game["tag_source"] = source or "cached tags (source unknown)"
            continue

        # When a prior run used a fallback, first try the same Steam page tags
        # the user sees in the store UI.
        if needs_tags and fallback_tags:
            wait_for_request()
            store_tags = fetch_store_popular_tags(game["appid"], args.country, args.language)
            last_request = time.time()
            if store_tags:
                game["tags"], game["tag_source"] = store_tags, f"Steam store popular tags ({args.language})"
                store_tag_count += 1

        needs_tags = not game["tags"].strip() or game["tags"].strip() == "{}" or game.get("tag_source", "").startswith(("genre fallback", "fallback ("))
        needs_genres = not game["genres"].strip() or game["genres"].strip() == "{}"
        details: dict[str, Any] = {}
        if needs_tags or needs_genres:
            wait_for_request()
            try:
                details = fetch_steamspy_details(game["appid"])
            except RuntimeError:
                save_games(games, args.country, snapshot)
                raise
            last_request = time.time()
            steamspy_genre = steamspy_genres(details.get("genre"))
            if steamspy_genre:
                game["genres"], game["genre_source"] = steamspy_genre, "SteamSpy"
            api_tags = steamspy_tags(details.get("tags")) if needs_tags else ""
            if api_tags:
                game["tags"], game["tag_source"] = api_tags, "SteamSpy community tags"
                steamspy_tag_count += 1

        # SteamSpy may have no genre field even though Steam's store metadata does.
        if not game["genres"].strip() or game["genres"].strip() == "{}":
            wait_for_request()
            store_genres, categories = fetch_store_genres(game["appid"], args.country, args.language)
            last_request = time.time()
            if store_genres:
                game["genres"], game["genre_source"] = store_genres, "Steam store appdetails"
            if categories:
                game["categories"] = categories

        needs_tags = not game["tags"].strip() or game["tags"].strip() == "{}" or game.get("tag_source", "").startswith(("genre fallback", "fallback ("))
        if needs_tags:
            wait_for_request()
            store_tags = fetch_store_popular_tags(game["appid"], args.country, args.language)
            last_request = time.time()
            if store_tags:
                game["tags"], game["tag_source"] = store_tags, f"Steam store popular tags ({args.language})"
                store_tag_count += 1

        needs_tags = not game["tags"].strip() or game["tags"].strip() == "{}" or game.get("tag_source", "").startswith(("genre fallback", "fallback ("))
        if needs_tags:
            if game["genres"].strip():
                game["tags"], game["tag_source"] = game["genres"], "genre fallback (Steam tags unavailable)"
            else:
                game["tags"], game["tag_source"] = "", "fallback (no tags or genres returned)"

        newly_checked += 1
        if newly_checked % 20 == 0:
            save_games(games, args.country, snapshot)
            print(f"Enriched {newly_checked} games this run; SteamSpy tags: {steamspy_tag_count}, Steam store tags: {store_tag_count}.")

    save_games(games, args.country, snapshot)
    matched = reorder_catalog(games)
    print(f"Saved {len(games)} ranked games with names, genres, and tag labels for {args.country.upper()} to {OUTPUT}")
    print(f"Enriched {newly_checked} games this run; SteamSpy tags: {steamspy_tag_count}, Steam store tags: {store_tag_count}.")
    genre_sources = {}
    for game in games:
        source = game.get("genre_source") or ("missing" if not game.get("genres") else "unknown")
        genre_sources[source] = genre_sources.get(source, 0) + 1
    print("Genre sources: " + ", ".join(f"{source}={count}" for source, count in sorted(genre_sources.items())))
    if len(games) < args.limit:
        print(f"Steam returned only {len(games)} entries; saved the available results without inventing additional ranks.")
    if matched:
        print(f"Added/updated {matched} ranked games and moved them to the top of games_catalog.csv with available tags/genres")


if __name__ == "__main__":
    main()
