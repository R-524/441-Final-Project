# Steam Game Recommender

Can play history rank a player's next positively reviewed game above other candidates? We trained logistic regression and a random forest on UCSD Steam libraries, then evaluated them on reviews our team collected directly from Steam. Each of 100 users had one later positive review and 28 or 29 candidate games.

Steam Top Sellers retrieved 25 targets in the top five (mean NDCG@5 0.179). The random forest retrieved 20 (0.131). Seven hits were shared. The paired 95% interval for the forest minus popularity was −0.131 to +0.037. The chart snapshot postdates most reviews. The [evaluation protocol](docs/review_ranking.md) and [paired analysis](docs/paired_ranking_analysis.md) cover the 15-user holdout subset and limitations.

## Reproduce the published tables and figure

From the repository root, use Python 3.12 and install the evaluation dependencies:

```sh
python3.12 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python analyze_review_outcomes.py
```

This reads the [saved per-user rankings](results/review_ranking/per_user.csv) and writes the [metric table](results/review_ranking/metric_summary.csv) and [hit overlap figure](results/review_ranking/top5_overlap.png). It runs offline after setup. The [data notes](docs/data.md) document collection and filtering.

## Retrain and evaluate from raw data

The UCSD Steam dataset (McAuley Lab) has full owned-game libraries with playtime
for about 88,000 users. We use it for training only; it is an existing research
dataset, so it is never used as the final test set.

The generated training rows are committed as `data/ucsd/ucsd_training.csv.gz`
(12 MB), so training and evaluation run right after cloning. To rebuild them,
download both raw files into `data/ucsd/` (ignored by Git) and run
`build_ucsd_training.py`:

- <https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_users_items.json.gz>
- <https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_games.json.gz>

```sh
python build_ucsd_training.py      # optional: rebuild from the raw downloads
python eval_review_ranking.py
python analyze_review_outcomes.py

# Optional UCSD development experiments
python train_ucsd.py
python train_ucsd.py --drop feature_count --output results/ucsd/ucsd_results_no_feature_count.json
```

`build_ucsd_training.py` hides 20% of each user's played games (users with at
least 5 played games that have tags). Hidden games played at least 10 hours are
positives; unowned games, sampled in proportion to ownership, are negatives
(2 per positive). Features are computed from the remaining history with the same
formula as `recommend.py`: `content_score`, its within-user percentile
`content_pct`, `feature_overlap`, `log_history_hours` and `feature_count`.
Popularity is excluded. The output (`data/ucsd/ucsd_training.csv.gz`) is
deterministic for a given seed; its hash and counts are in
`results/ucsd/ucsd_training.manifest.json`.

`train_ucsd.py` splits users 70/15/15, tunes logistic regression (C) and a
random forest (max depth) on validation AUC, refits on train+validation and
evaluates the test users once. It reports ROC-AUC, AP, per-user NDCG@5 (averaging relevance across tied scores) and
bootstrap 95% intervals for per-user NDCG@5 differences. Results are in
`results/ucsd/`.

Dropping the candidate feature count lowered random-forest NDCG@5 on the UCSD development test from 0.7672 to 0.7648. Logistic regression moved from 0.7625 to 0.7607. These are within-UCSD comparisons. The 100-user review experiment selects its own configuration using UCSD validation AUC and uses three features: content percentile, feature overlap and candidate feature count. See the [full](results/ucsd/ucsd_results.json) and [reduced](results/ucsd/ucsd_results_no_feature_count.json) development runs.

These labels are a proxy ("played a hidden game for a long time" vs. "does not
own it"), not interest ratings. Pooled AUC also penalises the raw content score,
whose scale differs between users; per-user NDCG@5 is the relevant ranking
metric. The data dates from around 2017, so tags may differ from current
SteamSpy tags.

Please cite the dataset authors as listed on
<https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data>.

## Reproducibility Verification

On December 12, 2026, we reproduced the experiments from commit
`9e31f9a` using Python 3.12 on macOS.

- All 25 unit tests passed.
- Steam data validation and the original review classification
  holdout results were reproduced exactly.
- The UCSD training dataset was rebuilt with 506,286 samples,
  matching the original SHA-256 hash.
- Final model hyperparameters and test-set metadata matched the
  original results.
- All 30 final ranking metrics matched within a numerical tolerance
  of 1e-8, and the per-user evaluation CSV was identical.
- UCSD development and feature ablation experiments were reproduced
  with only minor numerical differences in Random Forest results.

The original Steam development experiments were also reproduced
successfully using commit `a2cd3a5`. The current development package
manifest records an earlier hash of `recommend.py`, which causes
an integrity check failure in `reproduce_development.py` on commit
`9e31f9a`. The original commit passes all integrity and development
reproduction checks.

To reproduce the original development experiments without changing
the manifest, use commit `a2cd3a5` from the Git history.

The full raw Steam review cleaning process was not independently
reproduced. This verification covers the packaged Steam data,
UCSD data construction, model training, and evaluation.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests cover catalog creation, metadata persistence, repeat collection, enrichment
resume, recommendation order, ranking metrics, invalid evaluation splits,
reproducible candidate sampling, and completed rating export.

## Optional live Steam recommendations

The live collector uses Python's standard library and a Steam API key.

```sh
cp .env.example .env
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

Fill in `STEAM_API_KEY` and the participant's 17-digit `STEAM_ID` in `.env`.
The collector loads this file automatically. Game details must be visible to
`GetOwnedGames`; only collect libraries from people who agree to participate.
`.env` and collected user histories are ignored by Git.

## Collect data and recommend

Start small before fetching the default 1,000 best sellers:

```sh
python collect_steam_top_sellers.py --limit 30 --country US
python collect_steam_data.py
python collect_game_catalog.py
python enrich_game_tags.py
python audit_data.py
python recommend.py --limit 5
python recommend.py --method popularity --limit 5
```

`recommend.py` prompts for the collected SteamID. For scripts, pass `--user-id`.

- The best-seller collector saves `data/top_sellers.csv` and creates or updates
  `data/games_catalog.csv`, including tags for newly added games. This is Steam's
  Top Sellers search list, not a complete store catalog.
- `collect_steam_data.py` replaces that user's library snapshot in
  `data/interactions.csv` and preserves other users. Rerunning it does not append
  duplicate interactions. `snapshot_utc` is collection time, not play-event time.
- `collect_game_catalog.py` adds owned games missing from the local catalog.
  It merges local files; it does not download SteamSpy's full catalog. This keeps
  games outside the best-seller list available when building the user's profile.
- `enrich_game_tags.py` fetches missing metadata. Progress is stored on each AppID
  row, so changing catalog order does not skip games. Use `--limit 20` for a small
  batch or `--refresh` to recheck previously queried games.
- `audit_data.py` reports aggregate counts, duplicates, and the fraction of played
  user-game pairs with usable metadata. It does not print SteamIDs.

Tag requests are spaced at least 1.1 seconds apart. Collectors retry some remote
errors and save progress. Run only one collector at a time. They use SteamSpy
first, then Steam store pages/details where supported. Metadata may be missing
or stale; SteamSpy is a third-party source, not an authoritative player census.

The default store language is English to match SteamSpy labels. Existing caches
are reused; to refetch best-seller metadata after changing language, run:

```sh
python collect_steam_top_sellers.py --limit 30 --language english --refresh-metadata
```

Use a consistent language for all data. Changing the language does not translate
old catalog entries outside the refreshed best-seller list.

## Ranking

Content scores combine genres/tags with `log(1 + hours)` playtime weights and
inverse feature-frequency weighting. Owned games are excluded, and results stay
in score order. The Top Sellers rank is shown as context; it does not reorder
content recommendations. Popularity ranks unowned catalog entries by the saved
chart position. Both methods break equal scores by AppID.

The content CLI prints up to three shared genres/tags with the strongest
user-profile weights as a short explanation. The final offline test ranks both
content and popularity on the same per-user candidate set; candidates with no
content match or no saved chart rank receive score zero.

Games with missing metadata cannot contribute to a content profile. If no played
game has usable features, the content method reports an error. Both methods may
return fewer than the requested number of games if too few candidates have
positive scores.

## Optional original proposal: human-rating pilot

This workflow was developed for the original 0/1/2 interest-rating proposal;
it is not the final evaluation protocol used in the report.

Collect enough games for 30 unowned candidates with usable metadata, then create
a session. Stop other collectors before preparing the snapshot.

```sh
python collect_steam_top_sellers.py --limit 100 --country US
python prepare_ratings.py prepare --participant-id pilot-01 --split train --seed 42 --output-dir data/ratings/pilot-01
```

The script prompts for the collected SteamID. It selects 10 popular games, 10
distinct content matches, and 10 random games, then shuffles their presentation
order. If a source is short, random games fill the gap. It excludes owned games
and games without names or features, and fails if fewer than 30 are eligible.

Give the participant only `ratings.csv` and `instructions.txt` from that folder.
They fill `relevance` with 0 (no), 1 (maybe), or 2 (yes), and optionally add notes.
The sheet hides scores and selection sources. `manifest.json` records those
separately, along with the seed and hashes of the frozen data under `snapshot/`.
The snapshot includes only this participant's history, under their alias.
Session folders are ignored by Git and cannot be overwritten by the command.

After the participant finishes:

```sh
python prepare_ratings.py export --session data/ratings/pilot-01
python evaluate.py --data-dir data/ratings/pilot-01/snapshot --labels data/ratings/pilot-01/labels.csv --split train
```

Export rejects missing/invalid ratings, changed candidates, and modified snapshot
files. A pilot uses the `train` split; its metrics are development checks, not an
independent test result. See [the pilot record](docs/pilot.md) for what has actually
been verified and what still needs participant feedback.

## Optional human-rating evaluator

First check the evaluator without credentials or network access:

```sh
python evaluate.py --data-dir examples/demo --labels examples/demo/labels.csv
```

The demo uses invented games and ratings to test the pipeline. Its numbers are
not project results.

For actual evaluation, collect independent interest judgments following
[the evaluation plan](docs/evaluation.md), then run:

```sh
python evaluate.py --labels data/labels.csv --split validation --k 5
python evaluate.py --labels data/labels.csv --split test --k 5 --output data/reports/test.json
```

Required label columns: `user_id,appid,relevance,split`. Relevance is 0 (no),
1 (maybe), or 2 (yes); split is `train`, `validation`, or `test`. Each user must
belong to one split. Each candidate must be unowned, present in the catalog, and
rated exactly once. Use at least `k` rated candidates per user.

The report compares content and popularity on the same judged candidates using
mean per-user NDCG@k, Precision@k, and judged-pool coverage. Zero-score candidates
remain in the evaluation pool. These are point estimates; confidence intervals
and learned-model comparisons are future work. Do not tune methods on test labels.

## Optional model trained on human interest ratings

Create one rating session for each consenting participant, assigning that
participant to exactly one split before collecting labels. Complete and export
each sheet with `prepare_ratings.py export --session ...`. Keep all session
folders under `data/ratings/`; the runner verifies frozen snapshot hashes,
split assignment, candidate eligibility, and labels before training.

```powershell
python train_model.py --sessions-dir data/ratings --k 5
```

This fits a multinomial logistic (softmax) model using train participants,
selects L2 regularization on validation NDCG@5, refits on train plus validation,
then evaluates test participants once. It compares the learned ranker with
content and popularity on the same rated candidates. The report includes
per-user-averaged NDCG@5 and Precision@5 and 95% user-bootstrap intervals when
the test split has at least two users. It also saves model weights to
`data/reports/learned_model.json`. Features are within-participant content and
popularity score percentiles, overlap with played-game genres/tags, log total
history hours, and log candidate feature count. The ranking score is expected
relevance, `P(1) + 2*P(2)`.

The runner needs completed human labels in all three splits. It does not create
ratings, and no real metrics exist until it has run on collected labels. Aim
for multiple independent participants in every split; a split with one test
user has no useful population-level confidence interval. See
[`docs/evaluation.md`](docs/evaluation.md) for collection and interpretation.
