# CS441 Steam Game Recommendation Project

## Data Collection and Development Experiment Handoff

Prepared by Baobao Li (Bella)
December 10, 2026

## 1. Completed Work

- Collected real Steam reviews directly from Steam.
- Collected metadata for 30 Steam games.
- Pseudonymized user identifiers using HMAC.
- Merged, deduplicated and cleaned review data.
- Constructed historical user profiles and prediction targets.
- Performed stratified user-level dataset splitting.
- Extracted four features using the existing recommendation code.
- Completed majority and content-based baselines.
- Completed Logistic Regression and Random Forest experiments.
- Performed validation-based hyperparameter selection.
- Analyzed model complexity and feature importance.
- Verified that all 24 original project tests still pass.

No UCSD or existing ML benchmark was used for this pipeline.

## 2. Data Statistics

| Stage | Count |
|---|---:|
| Game catalog | 30 |
| V1 reviews | 27,238 |
| V2 reviews | 9,103 |
| Reviews before deduplication | 36,341 |
| Duplicate reviews | 1,999 |
| Unique reviews | 34,342 |
| Excluded updated reviews | 2,358 |
| Clean reviews | 31,984 |
| Clean users | 31,843 |
| Eligible users | 134 |
| Historical interactions | 141 |

## 3. Prediction Task

The current exploratory task predicts whether a user's later
Steam review recommends a target game, using information from
earlier reviewed games.

Label:
- 0: Negative Steam review.
- 1: Positive Steam review.

This is different from the original proposal's willingness-to-try
unowned games and Top-5 ranking evaluation.

Review timestamps are used as a proxy for historical interactions.
They do not necessarily represent purchase or play chronology.

The revised task and final evaluation protocol still require
team and TA confirmation.

## 4. Dataset Splits

| Split | Users | Histories | Positive | Negative |
|---|---:|---:|---:|---:|
| Training | 94 | 101 | 70 | 24 |
| Validation | 20 | 20 | 15 | 5 |
| Provisional Holdout | 20 | 20 | 15 | 5 |
| Total | 134 | 141 | 100 | 34 |

Random seed: 42.

No users overlap between splits.

Historical review timestamps strictly precede target timestamps.
Target-game playtime is excluded.

The provisional holdout has not been used for training,
feature extraction or model selection. It is not included
in this package and is not certified as an independent final test.

## 5. Features

1. content_score:
   Original playtime-weighted content matching score.

2. feature_overlap:
   Fraction of target game features appearing in user history.

3. log_history_hours:
   log(1 + total historical playtime in hours).

4. feature_count:
   log(1 + number of target game features).

Existing functions in recommend.py are reused.

Historical playtime_at_review is mapped to the input field
playtime_forever expected by the original recommender.

The December popularity ranking is excluded to avoid using
ranking information collected after historical target reviews.

Genres and tags are also retrospective metadata snapshots.
This is therefore not a fully time-correct historical forecast.

## 6. Development Results

| Method | Accuracy | Balanced Accuracy | ROC-AUC | AP |
|---|---:|---:|---:|---:|
| Majority | 0.7500 | 0.5000 | 0.5000 | 0.7500 |
| Content-based | N/A | N/A | 0.4400 | 0.7366 |
| Logistic Regression | 0.7500 | 0.5000 | 0.4267 | 0.7059 |
| Random Forest | 0.7500 | 0.5000 | 0.5867 | 0.8433 |

All results are validation results, not final test results.

Logistic Regression:
- L2 regularization.
- C values: 0.25, 0.5, 1, 2, 4.
- Selected C: 0.5.
- Training-only feature standardization.
- Maximum iterations: 500.

Random Forest:
- 100 trees.
- max_features = 1/3.
- Depth values: 2, 4, 8, 16, 32.
- Selected max_depth: 4.

Model selection uses validation ROC-AUC.
Classification threshold is 0.5.

## 7. Random Forest Complexity Analysis

| Depth | Train Accuracy | Val Accuracy | Train AUC | Val AUC |
|---|---:|---:|---:|---:|
| 2 | 0.7872 | 0.7500 | 0.8574 | 0.5800 |
| 4 | 0.8723 | 0.7500 | 0.9512 | 0.5867 |
| 8 | 0.9787 | 0.7000 | 1.0000 | 0.4800 |
| 16 | 1.0000 | 0.7000 | 1.0000 | 0.4933 |
| 32 | 1.0000 | 0.7000 | 1.0000 | 0.4933 |

Increasing tree depth improves training performance but
reduces validation performance beyond depth 4, indicating
possible overfitting.

## 8. Random Forest Feature Importance

| Feature | Importance |
|---|---:|
| feature_overlap | 0.285122 |
| content_score | 0.280642 |
| log_history_hours | 0.280499 |
| feature_count | 0.153736 |

These impurity-based importances do not establish causality.

## 9. Limitations

- Only 134 eligible users were obtained after preprocessing.
- 127 users have only one historical game.
- Validation contains 20 users and only five negative targets.
- The selected LR and RF models predict all validation samples
  as positive at threshold 0.5.
- RF has better observed validation AUC and AP, but statistical
  significance has not been established.
- The original Top-5 recommendation task remains unevaluated.
- A formal final evaluation protocol remains to be confirmed.
- The V2 collection encountered invalid API responses, so
  complete coverage of its date window is not established.

## 10. Environment

Python 3.12.11
NumPy 2.3.1
SciPy 1.16.0
Scikit-learn 1.7.1
Matplotlib 3.10.0

From the extracted package root:

    pip install -r requirements-handoff.txt
    python reproduce_development.py

The reproduction script reconstructs train/validation features
and reruns the model configurations without accessing holdout data.

The complete raw-review-to-split pipeline has not yet been
consolidated into a standalone reproducible script.

## 11. Remaining Work

- Confirm the revised task and independent final test protocol.
- Feature ablation.
- Precision-recall and ROC curves.
- Classification threshold analysis.
- Resolve the original popularity baseline.
- Final evaluation and statistical analysis.
- Recommendation application integration.
- Final report and video.

## 12. Repository and Data Privacy

Repository:
https://github.com/R-524/441-Final-Project

Branch: steam-data-collection
Base commit: abbd507

The original teammate code has not been modified.

The ZIP contains training and validation data only.
The original databases, HMAC key, API credentials and
holdout data are excluded.

Pseudonymized user data should be shared privately within
the team, not uploaded to a public repository.

