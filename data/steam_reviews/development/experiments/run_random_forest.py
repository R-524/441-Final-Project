import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import sklearn

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ==========================================
# 1. Configuration
# ==========================================

root = Path("data/steam_reviews/development")
feature_dir = root / "features"
output = root / "experiments"

report_file = output / "random_forest_validation.json"

FEATURE_NAMES = [
    "content_score",
    "feature_overlap",
    "log_history_hours",
    "feature_count"
]

DEPTH_VALUES = [2, 4, 8, 16, 32]
SEED = 42
N_ESTIMATORS = 100
MAX_FEATURES = 1 / 3

assert not report_file.exists(), (
    "Experiment report already exists."
)


# ==========================================
# 2. Verify frozen features
# ==========================================

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


manifest_path = feature_dir / "manifest.json"

manifest = json.loads(
    manifest_path.read_text()
)

assert manifest["features"] == FEATURE_NAMES
assert manifest["holdout_processed"] is False
assert manifest["popularity_included"] is False
assert manifest["target_playtime_included"] is False


def load_data(split):

    path = feature_dir / f"{split}_features.csv"

    assert sha256(path) == manifest[
        "feature_file_sha256"
    ][path.name]

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    X = np.array([
        [float(row[name]) for name in FEATURE_NAMES]
        for row in rows
    ])

    y = np.array([
        int(row["label"]) for row in rows
    ])

    users = {row["user_id"] for row in rows}

    assert len(users) == len(rows)
    assert np.isfinite(X).all()
    assert set(y) == {0, 1}

    return X, y, users


X_train, y_train, train_users = load_data("train")
X_val, y_val, val_users = load_data("validation")

assert X_train.shape == (94, 4)
assert X_val.shape == (20, 4)
assert not train_users & val_users

print("========== DATA VALIDATION ==========")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("User Overlap:", len(train_users & val_users))
print("Frozen Feature Hashes: PASSED")


# ==========================================
# 3. Evaluation function
# ==========================================

def evaluate(y, pred, scores):

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "classification_error": float(
            1 - accuracy_score(y, pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, scores)
        ),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist()
    }


# ==========================================
# 4. Train Random Forest models
# ==========================================

results = []
models = {}

print("\n========== RANDOM FOREST ==========")

for depth in DEPTH_VALUES:

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=depth,
        max_features=MAX_FEATURES,
        random_state=SEED
    )

    model.fit(X_train, y_train)

    assert model.classes_.tolist() == [0, 1]

    train_scores = model.predict_proba(
        X_train
    )[:, 1]

    val_scores = model.predict_proba(
        X_val
    )[:, 1]

    train_pred = (
        train_scores >= 0.5
    ).astype(int)

    val_pred = (
        val_scores >= 0.5
    ).astype(int)

    train_result = evaluate(
        y_train, train_pred, train_scores
    )

    val_result = evaluate(
        y_val, val_pred, val_scores
    )

    result = {
        "max_depth": depth,
        "train": train_result,
        "validation": val_result
    }

    results.append(result)
    models[depth] = model

    print(
        f"Depth={depth:<3} | "
        f"Train Acc={train_result['accuracy']:.4f} | "
        f"Val Acc={val_result['accuracy']:.4f} | "
        f"Val Balanced Acc={val_result['balanced_accuracy']:.4f} | "
        f"Train AUC={train_result['roc_auc']:.4f} | "
        f"Val AUC={val_result['roc_auc']:.4f} | "
        f"Val AP={val_result['average_precision']:.4f}"
    )


# ==========================================
# 5. Validation-based model selection
# ==========================================

best = max(
    results,
    key=lambda row: (
        row["validation"]["roc_auc"],
        -row["max_depth"]
    )
)

best_depth = best["max_depth"]
best_model = models[best_depth]

print("\n========== SELECTED MODEL ==========")

print("Best Max Depth:", best_depth)

print(json.dumps(
    best["validation"], indent=2
))


# ==========================================
# 6. Feature importance
# ==========================================

feature_importances = {
    name: float(weight)
    for name, weight in zip(
        FEATURE_NAMES,
        best_model.feature_importances_
    )
}

print("\n========== FEATURE IMPORTANCE ==========")

for name, weight in sorted(
    feature_importances.items(),
    key=lambda item: item[1],
    reverse=True
):

    print(
        name,
        "| Importance:", round(weight, 6)
    )


# ==========================================
# 7. Compare previous experiments
# ==========================================

logistic_file = output / "logistic_validation.json"

logistic = json.loads(
    logistic_file.read_text()
)

assert logistic["holdout_used"] is False

assert logistic["feature_manifest_sha256"] == sha256(
    manifest_path
)

comparison = {
    "majority_baseline": logistic["majority_baseline"],
    "content_baseline": logistic["content_baseline"],
    "logistic_regression": logistic[
        "selected_validation_metrics"
    ],
    "random_forest": best["validation"]
}

print("\n========== MODEL COMPARISON ==========")

for name, result in comparison.items():

    accuracy = result.get("accuracy")

    accuracy_text = (
        f"{accuracy:.4f}"
        if accuracy is not None else "N/A"
    )

    print(
        name,
        "| Accuracy:", accuracy_text,
        "| AUC:", round(result["roc_auc"], 6),
        "| AP:", round(result["average_precision"], 6)
    )


# ==========================================
# 8. Save experiment report
# ==========================================

report = {
    "task": "binary_steam_review_preference",
    "experiment_type": "development_validation",
    "random_seed": SEED,
    "sklearn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "features": FEATURE_NAMES,
    "feature_manifest_sha256": sha256(
        manifest_path
    ),
    "logistic_report_sha256": sha256(
        logistic_file
    ),
    "train_samples": len(y_train),
    "validation_samples": len(y_val),
    "holdout_used": False,
    "standardization_applied": False,
    "classification_threshold": 0.5,
    "selection_metric": "validation_roc_auc",
    "selection_tie_break": "smaller_max_depth",
    "n_estimators": N_ESTIMATORS,
    "max_features": MAX_FEATURES,
    "max_depth_values": DEPTH_VALUES,
    "random_forest_results": results,
    "selected_max_depth": best_depth,
    "selected_validation_metrics": best["validation"],
    "feature_importances": feature_importances,
    "model_comparison": comparison
}

with report_file.open(
    "x", encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2,
        allow_nan=False
    )

print("\n========== FINAL VALIDATION ==========")

print("Models fitted on Training only: PASSED")
print("Model selected using Validation only: PASSED")
print("Same features as Logistic Regression: PASSED")
print("Holdout Test: NOT USED")

print("\nSaved:", report_file)
print("RANDOM FOREST EXPERIMENT COMPLETED")
