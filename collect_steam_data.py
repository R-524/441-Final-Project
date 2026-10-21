"""Fetch one consenting Steam user's owned games and playtime."""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
import json

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "interactions.csv"
API_URL = "https://api.steampowered.com/IPlayerService/GetOwnedGames/v1/"


def load_local_env(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE settings without overriding existing environment vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        os.environ.setdefault(name.strip(), value)


def fetch_owned_games(api_key: str, steam_id: str) -> list[dict]:
    if not re.fullmatch(r"\d{17}", steam_id):
        raise ValueError(
            "STEAM_ID must be the 17-digit SteamID64, not a profile name or URL. "
            "You can find it on your Steam profile/account details."
        )
    if len(api_key) != 32 or not re.fullmatch(r"[A-Fa-f0-9]{32}", api_key):
        raise ValueError(
            "STEAM_API_KEY should contain only the 32-character key value "
            "(do not include 'Key:' or other text)."
        )
    params = urlencode({
        "key": api_key,
        "steamid": steam_id,
        "include_appinfo": 1,
        "include_played_free_games": 1,
    })
    request_url = f"{API_URL}?{params}"
    try:
        with urlopen(request_url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").strip()
        hints = {
            400: "Check that STEAM_ID is your 17-digit SteamID64 and that the API key is copied correctly.",
            401: "Steam rejected authentication. Check the API key in .env.",
            403: "Steam denied this request. Check the API key and retry later if rate-limited.",
        }
        # Do not include request_url: it contains the API key.
        raise RuntimeError(
            f"Steam API returned HTTP {error.code}. {hints.get(error.code, 'Check the Steam API settings.')}"
            + (f" Response: {detail[:500]}" if detail else "")
        ) from None
    except URLError as error:
        raise RuntimeError(f"Could not connect to the Steam API: {error.reason}") from None
    return payload.get("response", {}).get("games", [])


def save_interactions(steam_id: str, games: list[dict], output: Path = OUTPUT) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    exists = output.exists() and output.stat().st_size > 0
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["user_id", "appid", "name", "playtime_forever"],
        )
        if not exists:
            writer.writeheader()
        for game in games:
            writer.writerow({
                "user_id": steam_id,
                "appid": game["appid"],
                "name": game.get("name", ""),
                "playtime_forever": game.get("playtime_forever", 0),
            })


def main() -> None:
    load_local_env()
    api_key = os.getenv("STEAM_API_KEY", "").strip()
    steam_id = os.getenv("STEAM_ID", "").strip()
    if not api_key or not steam_id:
        raise SystemExit(
            "Missing Steam settings. Copy .env.example to .env, then fill in "
            "STEAM_API_KEY and STEAM_ID."
        )
    try:
        games = fetch_owned_games(api_key, steam_id)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    if not games:
        raise SystemExit(
            "No games returned. Check the SteamID and make sure the profile's game details are public."
        )
    save_interactions(steam_id, games)
    print(f"Saved {len(games)} owned-game records to {OUTPUT}")


if __name__ == "__main__":
    main()
