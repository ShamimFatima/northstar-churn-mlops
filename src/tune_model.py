import json
import numpy as np
import pandas as pd

from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict
)
from sklearn.pipeline import Pipeline

from features import ALL_FEATURES, TARGET, build_preprocessor

train = pd.read_csv("data/processed/train.csv", keep_default_na=False, na_values=[""])
X = train[ALL_FEATURES]
y = train[TARGET]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", HistGradientBoostingClassifier(random_state=42))
])

param_distributions = {
    "model__learning_rate": loguniform(0.02, 0.3),
    "model__max_iter": randint(100, 400),
    "model__max_leaf_nodes": randint(8, 48),
    "model__min_samples_leaf": randint(10, 80),
    "model__l2_regularization": loguniform(1e-3, 10)
}

print("===== RANDOMIZED SEARCH: 20 CANDIDATES, 5-FOLD CV =====")
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    random_state=42,
    verbose=1,
    refit=True
)
search.fit(X, y)

best_model = search.best_estimator_
print("\nBest CV ROC AUC:", round(search.best_score_, 4))
print("Best parameters:", search.best_params_)

print("\n===== OUT-OF-FOLD PROBABILITIES =====")
oof_prob = cross_val_predict(
    best_model, X, y,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

FN_COST = 500
CONTACT_COST = 50

def calculate_cost(probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    false_negatives = int(((y.to_numpy() == 1) & (predictions == 0)).sum())
    contacts = int(predictions.sum())
    return {
        "threshold": round(float(threshold), 2),
        "false_negatives": false_negatives,
        "contacts": contacts,
        "total_cost": int(false_negatives * FN_COST + contacts * CONTACT_COST)
    }

threshold_results = [
    calculate_cost(oof_prob, threshold)
    for threshold in np.arange(0.05, 0.951, 0.01)
]

best_threshold_result = min(
    threshold_results, key=lambda result: result["total_cost"]
)

baseline_half = calculate_cost(oof_prob, 0.50)
contact_nobody = calculate_cost(oof_prob, 1.01)
contact_everybody = calculate_cost(oof_prob, 0.00)

print("\n===== BUSINESS COST COMPARISON =====")
print("Threshold 0.50:", baseline_half)
print("Contact nobody:", contact_nobody)
print("Contact everybody:", contact_everybody)
print("Optimal threshold:", best_threshold_result)

report = {
    "best_cv_roc_auc": float(search.best_score_),
    "best_params": {
        key: float(value) if isinstance(value, (np.floating, float))
        else int(value) if isinstance(value, (np.integer, int))
        else value
        for key, value in search.best_params_.items()
    },
    "business_cost": {
        "false_negative_cost": FN_COST,
        "contact_cost": CONTACT_COST
    },
    "threshold_0_50": baseline_half,
    "contact_nobody": contact_nobody,
    "contact_everybody": contact_everybody,
    "optimal_threshold": best_threshold_result,
    "threshold_search": threshold_results
}

with open("reports/tuning.json", "w") as file:
    json.dump(report, file, indent=2)

print("\nSaved reports/tuning.json")
print("TASK 4 COMPLETED")
