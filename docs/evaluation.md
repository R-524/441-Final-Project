# Evaluation plan

The task is to rank unowned games by a player's interest in trying them. Playtime
is an input signal, not a dislike label or a direct measure of satisfaction.

## Collect judgments

1. Pilot the question and game cards with a few participants. Record how long
   annotation takes before committing to a recruitment target.
2. Assign each participant to train, validation, or test before collecting labels.
   Use each participant in only one split. Keep test judgments out of model choices.
3. Freeze the catalog, history snapshot, and candidate selection procedure with
   `prepare_ratings.py prepare`. Sampling version 1 takes 10 popular games, then
   the 10 highest-scoring remaining content matches, then 10 uniformly sampled
   remaining games. A source with fewer than 10 positive-score candidates is
   topped up uniformly from the remaining pool, recorded as `random_fill`.
   All games must be unowned and have a name and usable features. The command
   rejects a pool smaller than 30 instead of silently changing the experiment.
4. Show the same game information in random order, without the method, score,
   or chart rank. Ask: "Based on this information and your preferences, would
   you consider trying this game?" Use 0 = no, 1 = maybe, 2 = yes.
5. Record missing/uncertain judgments separately. Do not convert missing ratings
   or unowned games into negative labels. Evaluate only fully judged candidate
   pools shared by all methods and report how many users were excluded and why.

Store completed ratings in `data/labels.csv`:

```csv
user_id,appid,relevance,split
```

Use the same user identifier as `interactions.csv`. Keep these files local;
if sharing a de-identified copy, remap user IDs consistently in both files.
Keep a separate record of consent, card order, sampling seed, collection date,
country/language, and the frozen data snapshot. Snapshot timestamps record
collection time, not the time a game was bought or played.

## Pilot workflow

The generated session contains a participant-facing CSV and instructions, a
private manifest, and a frozen copy of the catalog, best-seller list, and the
participant's history. The history is remapped to the participant alias; other
users are not copied. Use one stable alias per person across sessions, and keep
the identity/split register separately. Different aliases for one person would
bypass the evaluator's user-overlap check.

Do not give participants the manifest: it contains the sampling source and model
scores. The pilot sheet presents names, genres, and optional store links. Tags
remain internal model features but are hidden to keep the rating sheet compact.
Store pages can change and contain popularity cues; record link usage in notes.
Before the main study, decide whether to use only frozen cards or collect frozen
descriptions for every candidate. Do not mix these protocols without reporting it.

After all ratings are filled, `prepare_ratings.py export` validates the sheet and
snapshot hashes and creates a `labels.csv` compatible with `evaluate.py`. Run the
evaluator against the session's `snapshot/`, not the mutable working data folder.
The export deliberately refuses incomplete pools. If a participant cannot rate
every item, keep the original sheet and record that outcome rather than invent
ratings or silently drop candidates. Decide a missing-data policy after the pilot
and before collecting the final test set.

Pilot sessions default to `train`. Use `--split train` when evaluating them and do
not present those results as held-out performance. Do not look at test ratings to
change sampling, question wording, or model settings.

## Current comparison

`evaluate.py` compares the fixed content score with popularity on identical
judged candidates. It does not fit a model. Unranked or zero-match candidates
receive score zero rather than being dropped; ties break by AppID. Users with
no usable played-game features cause an error, so missing histories cannot
silently improve results by removing difficult cases.

- NDCG@5 uses gain `2**relevance - 1` and logarithmic position discounts.
- Precision@5 counts only rating 2 as relevant.
- Metrics are averaged over users, giving each user equal weight.
- Users with all-zero relevance get NDCG zero and are counted in the report.
- Coverage is the union of recommended AppIDs divided by the union of judged
  candidate AppIDs. It is not coverage of the entire Steam store.
- At least five judgments per user are required for the default `--k 5`.

The output describes the judged candidate pool, not purchasing behavior or
long-term enjoyment. A pool drawn only from best sellers also limits what can
be claimed about discovering less popular games.

## Learned model

`train_model.py` implements the planned learned comparison with a multinomial
softmax logistic ranker. It predicts the three human relevance classes and ranks
by expected relevance, `P(1) + 2*P(2)`. Features are content-score percentile,
Top Sellers score percentile, overlap between candidate and played-game
genres/tags, log total playtime, and log candidate feature count. L2 values
0.001, 0.01, 0.1, and 1.0 are compared using validation-user mean NDCG@5.
The selected setting is refit on train plus validation users before the test
set is used. Content/popularity baselines and the model rank the identical
per-user judged candidates. Test metrics include user-bootstrap 95% intervals
when at least two test participants are available.

Run after collecting and exporting complete sessions for every split:

```powershell
python train_model.py --sessions-dir data/ratings --k 5
```

The script checks snapshot hashes so sessions remain tied to their original
catalog, history, and chart. It refuses duplicate participant aliases, missing
splits, unrated candidates, and candidates found in the participant's owned
library. It writes `data/reports/learned_model.json`. The model is a modest
course-project baseline; report its limitations, including small sample size,
subjective one-time interest labels, candidate-pool bias, and history coverage.
Do not claim improved performance unless the held-out metrics support it.

## Required human work and reporting

Recruit consenting participants, assign each person to exactly one split,
collect their interest ratings, and retain a separate consent/alias register.
Do not invent labels or use one person's aliases to appear as multiple users.
Record participant counts, collection dates, exclusions, and any protocol
changes. The project team must supply member names and contributions, verify
their code/data link and course submission, and write conclusions from the
actual held-out report. The assignment also requires the team to create its
own short presentation/video; those assets cannot be generated from fabricated
results.

Do not call a random split of cumulative playtime records a temporal evaluation.
The current collector stores library snapshots, not a sequence of play events.
