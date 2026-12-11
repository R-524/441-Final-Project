# Data description

Checked December 10, 2026; holdout added and checked December 11, 2026 (commit `5f5e321`).
Run `python check_review_data.py` to repeat every check below; it writes
`results/data_check.json` and exits non-zero if anything fails.

## Datasets and their roles

| Dataset | Source | Role | In this repository |
| --- | --- | --- | --- |
| Steam reviews (30 games) | Steam `IUserReviewsService/GetAppReviews`, collected by us | **Final test set** for recommendation (see below); also the original review-sentiment task | Yes, all three splits |
| Game catalog and Top Sellers | SteamSpy and Steam store pages, US store, English | Genres and tags for all features; popularity baseline | Yes |
| UCSD Steam libraries | McAuley Lab research dataset | Training and validation of the learned models; never a test set | Raw files are downloaded, not committed |
| Interest ratings (0/1/2) | Planned participants, via `prepare_ratings.py` | Planned in the proposal; not collected (the team chose not to recruit participants) | No |

## Final train / validation / test data

| Use | Data | Users | Rows | Defined in |
| --- | --- | ---: | ---: | --- |
| Train | UCSD libraries, 70% of users | 33,771 | 355,014 | `train_ucsd.py`, seed 42 |
| Validation (choose C and tree depth) | UCSD libraries, 15% of users | 7,237 | 75,327 | `train_ucsd.py`, seed 42 |
| Test (UCSD, development check only) | UCSD libraries, 15% of users | 7,237 | 75,945 | `train_ucsd.py`, seed 42 |
| **Final test** | Review users whose target review is positive (train 70 + validation 15 + holdout 15) | **100** | 100 targets, 2,896 candidates | `eval_review_ranking.py` |

UCSD rows come from `build_ucsd_training.py` (48,245 eligible users, seed 42;
counts and data hash in `results/ucsd/ucsd_training.manifest.json`). The final
test design and results are in [review_ranking.md](review_ranking.md); results
for the 15 holdout users alone are reported separately there.

Overlap between training and final test users cannot be checked user by user:
UCSD identifies users by their 2017 Steam profile, while review users are HMAC
pseudonyms whose key is not shared. The two sets come from different years,
different collection methods (full libraries vs. reviews of 30 games on the
December 2026 Top Sellers list) and different labels, so a shared user would not reveal any
test answer. Within the UCSD data, train, validation and test users are
disjoint by construction; within the review data, train and validation users are
disjoint (checked below).

## Files

All review files are under `data/steam_reviews/`.

**`games_catalog.csv`** (30 games, one row per AppID)

| Column | Meaning |
| --- | --- |
| `appid` | Steam AppID, join key |
| `name` | Store name |
| `genres` | `|`-separated Steam genres |
| `categories` | Empty for all 30 games; not used |
| `tags` | `|`-separated user tags |
| `genre_source`, `tag_source` | Where genres/tags came from |

**`top_sellers.csv`**: the same 30 AppIDs with `rank`, `country` (US) and
`snapshot_utc` (2026-12-09 23:24 UTC). Not used as a feature for the review
task, because the snapshot is later than most reviews.

**`development/splits/<split>/histories.csv`**: earlier reviews used as input.

| Column | Meaning |
| --- | --- |
| `user_id` | HMAC-SHA256 pseudonym of the SteamID. The key is not shared, so IDs cannot be reversed or joined with other data |
| `appid` | Reviewed game |
| `playtime_at_review` | Minutes played in that game when the review was written |
| `timestamp` | Review creation time, Unix seconds (UTC) |

**`development/splits/<split>/targets.csv`**: one later review per user.

| Column | Meaning |
| --- | --- |
| `user_id`, `appid`, `timestamp` | As above |
| `label` | 1 = positive review (`voted_up`), 0 = negative review |

**`development/features/<split>_features.csv`**: one row per target, built
from the history with `recommend.py`: `content_score`, `feature_overlap`,
`log_history_hours`, `feature_count`, `label`.

## Label and time definitions

- The label is Steam's thumbs up/down on the target review. It measures
  satisfaction after playing, not willingness to try an unowned game, so it is a
  proxy for the project's main task.
- `timestamp` is `timestamp_created`. Reviews edited after creation
  (`timestamp_updated` differs) were excluded, so the label is the original one.
- Every history review is strictly earlier than the user's target review, and
  the target game never appears in that user's history.
- Target playtime is not used. History playtime is mapped to
  `playtime_forever`, the field `recommend.py` expects.
- Genres and tags are a December 2026 snapshot applied to reviews from March to
  December 2026, so features are not fully time-correct.

## Cleaning (from the collection handoff)

| Stage | Count |
| --- | ---: |
| Reviews collected (first pass + Oct 1–Dec 8 window for 3 games) | 36,341 |
| Duplicate reviews removed | 1,999 |
| Edited reviews removed | 2,358 |
| Clean reviews | 31,984 |
| Clean users | 31,843 |
| Users with at least one earlier review and a target (eligible) | 134 |

Reviews missing a SteamID, playtime, creation time or vote were skipped at
collection, never filled in. The raw database and the script that turns clean
reviews into splits are held by the data collector and are not yet in the
repository, so the steps above cannot be rerun from raw data here.

## Review splits (checked)

| Split | Users | History rows | Positive | Negative | Dates (UTC) |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 94 | 101 | 70 | 24 | 2026-03-10 to 2026-12-10 |
| Validation | 20 | 20 | 15 | 5 | 2026-04-29 to 2026-12-09 |
| Holdout test | 20 | 20 | 15 | 5 | 2026-10-01 to 2026-12-09 |

Stratified by label at the user level, seed 42. Checked results:

- No empty cells, duplicate rows, or duplicate user-game pairs in any file.
- Every AppID is in the catalog; labels are only 0 or 1; no negative playtime.
- One target per user, and every user has a history.
- No user is in more than one split (train, validation, holdout).
- Features recomputed from the splits match the saved feature files exactly
  (`reproduce_development.py` also passes).

The holdout files match the SHA-256 hashes and counts recorded in
`splits/manifest.json` before any model was built, so they are the files
produced by the original split. All 20 holdout users come from the October 1 –
December 8 collection window and their targets cover only 9 games, so the
holdout is not distributed like train and validation.

## Known limitations

- 87 of 94 train users and all 40 validation and holdout users have only one history game,
  so most user profiles are built from a single game.
- Validation has only 5 negative examples; metrics on it are very noisy.
- Only 30 games are covered: 23 appear as train targets, 14 as validation targets.
- Catalog quality: `categories` is empty for every game; 10 games use Steam store
  tags instead of SteamSpy tags; *Attack on Titan 3* has only the genre "Action"
  (tags unavailable) and is the target for 2 training users.
- History playtime ranges from 10 minutes to about 5,460 hours (median 51 hours).
- The second collection window met invalid API responses, so its coverage is
  not guaranteed complete.

## Reproduce

```sh
python check_review_data.py
pip install -r requirements-handoff.txt
python reproduce_development.py
```

The second command set pins the versions used for the saved results; the
checks were also rerun with scikit-learn 1.9.1 and NumPy 2.5.3 and passed.
