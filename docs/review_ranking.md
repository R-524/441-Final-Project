# Recommendation test from Steam reviews

This test uses only data we collected (the Steam review splits in
`data/steam_reviews/`). The learned models are trained and tuned on the UCSD
Steam libraries only, so no review user is seen before testing.

```sh
python build_ucsd_training.py      # once, see README
python eval_review_ranking.py
```

Outputs: `results/review_ranking/results.json` and `per_user.csv`.

## Test set

- Users whose target review is positive: 85 (70 from the train split, 15 from
  validation; the holdout split is not in the repository and is included
  automatically if its files are added).
- For each user, the positively reviewed target game is hidden among every
  catalog game the user has not reviewed: 29 candidates for 81 users, 28 for 4.
- Each method ranks the candidates from the user's earlier reviews. There is one
  relevant game per user. Ties are scored by their expected rank.

## Methods

| Method | Score |
| --- | --- |
| Random | Expected value of a random order |
| Popularity | Top Sellers rank (snapshot 2026-12-09) |
| Content | `recommend.py` content score |
| Logistic regression, random forest | Trained on UCSD rows with `content_pct`, `feature_overlap`, `feature_count`; C and depth chosen on UCSD validation AUC (C = 10, depth 8) |

The raw content score and history hours are left out of the learned models:
the raw score grows with catalog size (UCSD has 31,994 games, the review
catalog 30), and history hours are the same for every candidate of a user.

## Results (85 users, K = 5)

| Method | Hit@5 | NDCG@5 | MRR |
| --- | ---: | ---: | ---: |
| Random | 0.173 | 0.102 | 0.137 |
| Popularity | **0.259** | **0.175** | **0.209** |
| Content | 0.212 | 0.124 | 0.160 |
| Logistic regression | 0.212 | 0.124 | 0.161 |
| Random forest | 0.235 | 0.155 | 0.188 |

Paired NDCG@5 differences (user bootstrap 95% CI, Wilcoxon signed-rank p):

| Comparison | Difference | 95% CI | p |
| --- | ---: | --- | ---: |
| Random forest − content | +0.030 | [−0.001, +0.064] | 0.070 |
| Random forest − popularity | −0.021 | [−0.109, +0.072] | 0.68 |
| Content − popularity | −0.051 | [−0.138, +0.041] | 0.27 |
| Popularity − random | +0.073 | [+0.006, +0.146] | 0.39 |
| Content − random | +0.022 | [−0.031, +0.083] | 0.037 |

No method is significantly better than popularity. The random forest is close
to significantly better than the content rule, and logistic regression ranks the
target exactly where the content rule does. The two tests disagree on the
comparisons with random, so neither of those is a firm result.

## Limitations

- Small test: 85 users, one relevant game each, so intervals are wide.
- The candidate pool is 29 top sellers, which favours popularity; the chart
  snapshot is also later than most reviews.
- Most users have one history game, so profiles are thin.
- Unreviewed candidates are not known dislikes; a user may like several of them.
- The relevant game is one the user chose to play and review, which differs
  from the proposal's "would you try this unowned game" ratings.
