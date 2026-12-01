import json
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from features import ALL_FEATURES, TARGET, build_preprocessor

train = pd.read_csv("data/processed/train.csv", keep_default_na=False, na_values=[""])
X = train[ALL_FEATURES]
y = train[TARGET]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "logistic_regression": LogisticRegression(max_iter=2000),
    "balanced_logistic_regression": LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        random_state=42
    ),
    "knn": KNeighborsClassifier(n_neighbors=25, weights="distance")
}

scoring = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1"
}

results = []

for name, estimator in models.items():
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", estimator)
    ])

    scores = cross_validate(
        pipeline, X, y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    row = {"model": name}
    for metric in scoring:
        row[metric] = round(float(scores[f"test_{metric}"].mean()), 4)
    results.append(row)
    print(name, row)

report = pd.DataFrame(results).sort_values(
    "roc_auc", ascending=False
)
report.to_csv("reports/model_comparison.csv", index=False)

print("\n===== MODEL RANKING =====")
print(report.to_string(index=False))
print("\nSaved reports/model_comparison.csv")
