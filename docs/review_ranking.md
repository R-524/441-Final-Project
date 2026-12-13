# Recommendation test from Steam reviews

This test uses only data we collected (the Steam review splits in
`data/steam_reviews/`). The final learned models are trained and tuned
only on the UCSD Steam libraries. However, 85 of the 100 Steam review
users were examined during preliminary development. We therefore also
report results separately for the 15 positive holdout users. User
overlap between the UCSD and Steam datasets cannot be verified.

```sh
python build_ucsd_training.py      # optional, training rows are committed
python eval_review_ranking.py
python eval_review_holdout.py      # original review task, holdout only
```

Outputs: `results/review_ranking/` and `results/review_holdout/`.

## Test set

- Users whose target review is positive: 100 (70 from the train split, 15 from
  validation, 15 from the holdout).
- For each user, the positively reviewed target game is hidden among every
  catalog game the user has not reviewed: 29 candidates for 96 users, 28 for 4.
- Each method ranks the candidates from the user's earlier reviews. There is one
  relevant game per user. Ties are scored by their expected rank.
- The full test set (2,896 rows: user, split, candidate game, `relevant`, model
  features) is saved in `results/review_ranking/test_candidates.csv`.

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

## Results: all 100 users (K = 5)

| Method | Hit@5 | NDCG@5 | MRR |
| --- | ---: | ---: | ---: |
| Random | 0.173 | 0.102 | 0.137 |
| Popularity | **0.250** | **0.179** | **0.217** |
| Content | 0.200 | 0.114 | 0.150 |
| Logistic regression | 0.200 | 0.114 | 0.151 |
| Random forest | 0.200 | 0.131 | 0.173 |

Paired NDCG@5 differences (user bootstrap 95% CI, Wilcoxon signed-rank p):

| Comparison | Difference | 95% CI | p |
| --- | ---: | --- | ---: |
| Random forest − content | +0.018 | [−0.011, +0.049] | 0.27 |
| Random forest − popularity | −0.047 | [−0.131, +0.037] | 0.28 |
| Content − popularity | −0.065 | [−0.148, +0.017] | 0.12 |
| Popularity − random | +0.077 | [+0.012, +0.147] | 0.24 |
| Content − random | +0.012 | [−0.033, +0.063] | 0.009 |

No method is significantly better than popularity, and the learned models are
not significantly better than the content rule. Logistic regression achieves the same Hit@5 and
NDCG@5 as the content rule, with a slightly different MRR. The two tests disagree on the
comparisons with random, so neither of those is a firm result.

## Results: the 15 holdout users only

These 15 positive holdout users were not used during preliminary model development. They are included in the full 100-user evaluation.

| Method | Hit@5 | NDCG@5 | MRR |
| --- | ---: | ---: | ---: |
| Random | 0.172 | 0.102 | 0.137 |
| Popularity | 0.200 | 0.200 | 0.263 |
| Content | 0.133 | 0.055 | 0.093 |
| Logistic regression | 0.133 | 0.055 | 0.093 |
| Random forest | 0.000 | 0.000 | 0.083 |

With 15 users every interval is wide (for example, random forest − popularity:
−0.200, CI [−0.400, 0.000]); no difference is significant. Holdout targets
cover only 9 games, all from the October–December collection window.

## Original review task on the holdout

`eval_review_holdout.py` runs the collector's original protocol once: predict
whether the target review is positive, with LR (C = 0.5) and RF (depth 4) fit
on the 94 train users and chosen earlier on validation. Holdout: 20 users,
15 positive, 5 negative.

| Method | ROC-AUC | 95% CI | AP | Accuracy | Balanced accuracy |
| --- | ---: | --- | ---: | ---: | ---: |
| Majority (always positive) | 0.500 | – | 0.750 | 0.750 | 0.500 |
| Content score | 0.453 | [0.16, 0.76] | 0.737 | – | – |
| Logistic regression | 0.480 | [0.20, 0.76] | 0.786 | 0.750 | 0.500 |
| Random forest | 0.427 | [0.08, 0.77] | 0.707 | 0.750 | 0.500 |

Both models predict every holdout review as positive, and no method is better
than chance. With 5 negatives the intervals cover most of [0, 1].

## Limitations

- Small test: 100 users, one relevant game each, so intervals are wide.
- The candidate pool is 29 top sellers, which favours popularity; the chart
  snapshot is also later than most reviews.
- Most users have one history game, so profiles are thin.
- Unreviewed candidates are not known dislikes; a user may like several of them.
- The relevant game is one the user chose to play and review, which differs
  from the proposal's "would you try this unowned game" ratings.
