# Steam Game Recommender (starter)

test

A small educational project that collects game ownership/playtime for a consenting Steam user and recommends games with matching genres. It begins with a transparent content-based scoring baseline; it is not yet a trained collaborative-filtering model.

## 1. Setup

Use Python 3.10+:

```powershell
cd steam_game_recommender
py -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

Put your replacement Steam Web API key and your own 64-bit SteamID in `.env`. Do not commit or share that file. The collector reads `.env` automatically, so run:

```powershell
& D:\anaconda3\envs\cs441\python.exe .\collect_steam_data.py
```

Steam profile game details must be public for `GetOwnedGames` to return the library. Only collect data from people who have agreed to participate. The collector appends records to `data/interactions.csv`; avoid committing that file because it contains personal play history.

## 2. Download game catalog data

The collector uses the public SteamSpy API; it does not need your Steam API key. By default, it downloads one page (up to 1,000 games) to check the output:

```powershell
& D:\anaconda3\envs\cs441\python.exe .\collect_game_catalog.py
```

Data is saved to `data/games_catalog.csv`. The collector can continue in chunks, remembering its next page and respecting SteamSpy's roughly one-request-per-minute limit for full-catalog pages:

```powershell
# Continue with the next page (up to 1,000 additional games)
& D:\anaconda3\envs\cs441\python.exe .\collect_game_catalog.py --pages 1

# Keep fetching until SteamSpy has no more pages; this can take a long time
& D:\anaconda3\envs\cs441\python.exe .\collect_game_catalog.py --all
```

The first `all` pages provide a broad catalog, but may omit detailed genres/tags. Enrich the catalog through SteamSpy's per-game appdetails endpoint:

```powershell
# Enrich all remaining catalog rows (default behavior)
& D:\anaconda3\envs\cs441\python.exe .\enrich_game_tags.py

# Optional: just enrich the next 100 rows as a preview
& D:\anaconda3\envs\cs441\python.exe .\enrich_game_tags.py --limit 100
```

The enrichment saves progress every 10 rows and resumes from its checkpoint. SteamSpy permits about one appdetails request per second, so 1,000 games take at least around 17 minutes. The `tags` column contains `|`-separated user-voted tags. Some apps may still have no tag data; the script reports how many remain rather than inventing tags. The recommender uses both tags and genres when available.

SteamSpy data is third-party and estimated; it is not Valve's authoritative all-player average. Its catalog is games with ownership data, not literally every Steam app, DLC, demo, or tool. Newly released games may be less reliable.

The recommender automatically uses `games_catalog.csv` when it exists, and otherwise falls back to the hand-curated `data/games.csv`.

## 3. Refresh the Top Sellers search results

The collector pages through Steam's complete Top Sellers search results (the list opened by “See all”), rather than the separate Charts page. It then fetches each game's community tags and genres from SteamSpy and saves rank, AppID, name, genres, tags, and tag source in `data/top_sellers.csv`. The default is 1,000 games:

```powershell
& D:\anaconda3\envs\cs441\python.exe .\collect_steam_top_sellers.py --country US
```

Use `--country CN` for the China store region. You can set another count with `--limit 500`. The public store search and SteamSpy lookup do not use the Steam Web API key. SteamSpy allows roughly one appdetails request per second. If SteamSpy omits user tags, the collector reads popular user-defined tags from the game's Steam store page (Chinese by default; choose `--language english` if preferred). If SteamSpy omits genres, it falls back to Steam's public appdetails endpoint, saving official genres and categories separately. The script saves progress every 20 games and reuses metadata from a previous `top_sellers.csv` run when restarted. It also adds/updates those games and available labels in `games_catalog.csv`, which the recommender reads. If neither tag source has tags, `tags` falls back to genres (or `其他` if no genres are returned); `tag_source` and `genre_source` identify their origins.

## 4. Generate recommendations

```powershell
python recommend.py
```

The script builds a weighted profile from the user's playtime and game genres/tags, excludes already-owned games, selects the best-matching candidates, then displays those candidates in their original catalog order. More playtime increases a feature's weight, with logarithmic dampening so one very long game does not dominate.

## Project data and ML concepts

- `interactions.csv` is the user–game interaction table (implicit feedback; playtime is a noisy preference signal, not a direct like/dislike label).
- `games_catalog.csv` contains collected game metadata and item features (genres and tags); `games.csv` is a small manual fallback.
- The current model is a content-based baseline. Compare it against popularity recommendations before adding a more complex method.
- With opt-in data from many users, a next step is implicit matrix factorization/collaborative filtering. Split each user's interactions by time for train/validation/test to avoid using future play history to predict the past.

This starter does not scrape Steam pages or attempt to enumerate other people's profiles. Review Steam's current Web API terms and endpoint documentation before expanding collection.
