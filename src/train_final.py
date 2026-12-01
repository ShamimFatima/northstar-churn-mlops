import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.pipeline import Pipeline

from features import ALL_FEATURES, TARGET, build_preprocessor

train = pd.read_csv("data/processed/train.csv", keep_default_na=False, na_values=[""])
test = pd.read_csv("data/processed/test.csv", keep_default_na=False, na_values=[""])

X_train, y_train = train[ALL_FEATURES], train[TARGET]
X_test, y_test = test[ALL_FEATURES], test[TARGET]

with open("reports/tuning.json") as file:
    tuning = json.load(file)

best_params = tuning["best_params"]
model_params = {
    key.replace("model__", ""): value
    for key, value in best_params.items()
}

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", HistGradientBoostingClassifier(
        random_state=42, **model_params
    ))
])

print("===== TRAIN FINAL MODEL =====")
pipeline.fit(X_train, y_train)

probabilities = pipeline.predict_proba(X_test)[:, 1]
threshold = tuning["optimal_threshold"]["threshold"]
predictions = (probabilities >= threshold).astype(int)

metrics = {
    "roc_auc": float(roc_auc_score(y_test, probabilities)),
    "average_precision": float(average_precision_score(y_test, probabilities)),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(y_test, predictions, zero_division=0)),
    "recall": float(recall_score(y_test, predictions, zero_division=0)),
    "f1": float(f1_score(y_test, predictions, zero_division=0)),
    "threshold": float(threshold),
    "contact_rate": float(predictions.mean()),
    "false_negatives": int(((y_test.to_numpy() == 1) & (predictions == 0)).sum()),
    "contacts": int(predictions.sum())
}

metrics["estimated_business_cost"] = int(
    metrics["false_negatives"] * 500 + metrics["contacts"] * 50
)

print("\n===== HOLDOUT TEST METRICS =====")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))

if metrics["roc_auc"] < 0.75:
    raise SystemExit("QUALITY GATE FAILED: holdout ROC AUC below 0.75")

print("\n===== SENIOR CITIZEN SUBGROUP CHECK =====")
subgroup_results = {}
for group in sorted(X_test["senior_citizen"].dropna().unique()):
    mask = X_test["senior_citizen"] == group
    subgroup_results[str(int(group))] = {
        "records": int(mask.sum()),
        "roc_auc": float(roc_auc_score(y_test[mask], probabilities[mask]))
        if y_test[mask].nunique() == 2 else None,
        "recall": float(recall_score(
            y_test[mask], predictions[mask], zero_division=0
        ))
    }
print(json.dumps(subgroup_results, indent=2))

print("\n===== PERMUTATION IMPORTANCE =====")
importance = permutation_importance(
    pipeline, X_test, y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=1
)
importance_df = pd.DataFrame({
    "feature": ALL_FEATURES,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
}).sort_values("importance_mean", ascending=False)

importance_df.to_csv("reports/permutation_importance.csv", index=False)
print(importance_df.to_string(index=False))

joblib.dump(pipeline, "models/churn_model.joblib")

metadata = {
    "model_type": "HistGradientBoostingClassifier",
    "features": ALL_FEATURES,
    "target": TARGET,
    "decision_threshold": threshold,
    "training_rows": len(train),
    "test_rows": len(test),
    "best_parameters": best_params,
    "holdout_metrics": metrics,
    "senior_citizen_subgroups": subgroup_results
}

with open("models/metadata.json", "w") as file:
    json.dump(metadata, file, indent=2)

with open("reports/final_metrics.json", "w") as file:
    json.dump(metadata, file, indent=2)

with open("reports/model_card.md", "w") as file:
    file.write(f"""# NorthStar Telecom Churn Model Card

## Model
HistGradientBoostingClassifier with a preprocessing pipeline.

## Intended use
Prioritize customers who may churn so retention teams can contact them.

## Data and leakage controls
- Training records: {len(train)}
- Holdout records: {len(test)}
- Post-outcome feature `retention_call_made` excluded from production features.
- Holdout set was not used for model tuning or threshold selection.

## Decision threshold
{threshold}

## Holdout performance
- ROC AUC: {metrics['roc_auc']:.4f}
- Average precision: {metrics['average_precision']:.4f}
- Precision: {metrics['precision']:.4f}
- Recall: {metrics['recall']:.4f}
- F1: {metrics['f1']:.4f}
- Contact rate: {metrics['contact_rate']:.4f}
- Estimated business cost: {metrics['estimated_business_cost']}

## Limitations
Performance may change as customer behavior and data distributions evolve.
Monitor input drift and evaluate model performance on newly labelled data.
""")

print("\nSaved:")
print("models/churn_model.joblib")
print("models/metadata.json")
print("reports/final_metrics.json")
print("reports/model_card.md")
print("reports/permutation_importance.csv")
print("TASK 5 COMPLETED")
