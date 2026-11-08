# Evaluation plan

The task is to rank unowned games by a player's interest in trying them. Playtime
is an input signal, not a dislike label or a direct measure of satisfaction.

## Collect judgments

1. Pilot the question and game cards with a few participants. Record how long
   annotation takes before committing to a recruitment target.
2. Assign each participant to train, validation, or test before collecting labels.
   Use each participant in only one split. Keep test judgments out of model choices.
3. Freeze the catalog, history snapshot, and candidate selection procedure. A
   possible starting point is 30 unowned games per participant: 10 popular,
   10 high-scoring content recommendations, and 10 random games, deduplicated.
   Fill duplicates using the same predeclared sampling rule for every user.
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

## Next experiments

After collecting training labels, compare regularized logistic regression and
a small random forest using the same user-game features. Select hyperparameters
on validation users, freeze the model, then run the test comparison once. Add
paired confidence intervals by resampling users; the current report gives point
estimates only. Record failures and analyze results by history coverage.

Do not call a random split of cumulative playtime records a temporal evaluation.
The current collector stores library snapshots, not a sequence of play events.
