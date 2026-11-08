# Pilot record

Prepared November 8, 2026, 00:50 UTC (November 7 in Illinois).
This records a live pipeline check with one consenting user. No interest ratings
have been collected, and no recommendation-quality result is claimed.

## Verified

| Check | Result |
| --- | --- |
| Public best-seller collection | 100 games, US store, English requested |
| Catalog after merging owned games | 167 unique AppIDs, no duplicates |
| User library | 80 owned games, no duplicate user-game pairs |
| Games with nonzero playtime | 60 |
| Played games with usable genres/tags | 58 / 60 (96.7%) |
| Eligible unowned games with names and features | 87 |
| Rating sheet | 30 distinct unowned games, all ratings blank |
| Sampling | 10 popularity, 10 content, 10 random; seed 42 |
| Split | train, for development only |
| Snapshot | Catalog, this user's aliased history, and best-seller list |

The rating sheet was generated from the real collected data. It contains game
information and optional store links, but no recommendation scores or sources.
The private manifest records those details, presentation order, and snapshot
hashes. Personal histories, the manifest, and the rating sheet remain local.

The library initially returned no games, then returned games with all playtimes
zero. After the participant adjusted visibility settings, collection returned
usable playtime. Missing metadata remains for two played games. These are
practical collection limits to check when onboarding other participants.

## Still to collect

- The participant's 0/1/2 interest ratings and any reasons an item cannot be rated.
- Time spent completing the sheet, including time opening store links.
- Whether “maybe” and “yes” are easy to distinguish.
- Whether names, genres, and tags are sufficient, or frozen descriptions are needed.
- A pilot with another one or two consenting users before fixing recruitment targets.

Do not fill these gaps with generated ratings. Do not treat this user's pilot
as an independent test after using it to change the protocol.

## Reproduce

With the participant's consent and local configuration in place:

```sh
python collect_steam_data.py
python collect_steam_top_sellers.py --limit 100 --country US --language english
python collect_game_catalog.py
python enrich_game_tags.py
python audit_data.py
python prepare_ratings.py prepare --participant-id pilot-02 --split train --seed 42 --output-dir data/ratings/pilot-02
```

The preparation command prompts for the collected SteamID. Use a fresh session
directory and a stable alias for each person. Live Steam lists may change; the
original session snapshot is the reference for its candidates and scores.

After the human participant finishes their sheet:

```sh
python prepare_ratings.py export --session data/ratings/pilot-02
python evaluate.py --data-dir data/ratings/pilot-02/snapshot --labels data/ratings/pilot-02/labels.csv --split train
```

Automated checks cover reproducibility, source shortages, exclusion of owned or
unusable games, blank ratings, snapshot changes, and completed exports. The
synthetic test ratings used by these checks are not pilot observations.
