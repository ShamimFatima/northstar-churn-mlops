import json
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from features import (
    ALL_FEATURES, LEAKY_FEATURES, NUMERIC_FEATURES, TARGET,
    build_preprocessor
)

# Production dataset: leakage column is already excluded
clean = pd.read_csv("data/processed/customers_clean.csv", keep_default_na=False, na_values=[""])
train, test = train_test_split(
    clean, test_size=0.20, stratify=clean[TARGET], random_state=42
)
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print(f"Production split: train={len(train)}, test={len(test)}")


def evaluate(name, model, train_df, test_df, features):
    model.fit(train_df[features], train_df[TARGET])
    proba = model.predict_proba(test_df[features])[:, 1]
    pred = (proba >= 0.5).astype(int)

    result = {
        "model": name,
        "accuracy": round(float(accuracy_score(test_df[TARGET], pred)), 3),
        "roc_auc": round(float(roc_auc_score(test_df[TARGET], proba)), 3),
        "recall": round(float(recall_score(test_df[TARGET], pred, zero_division=0)), 3),
        "f1": round(float(f1_score(test_df[TARGET], pred, zero_division=0)), 3),
    }
    print(name, result)
    return result


results = []

results.append(evaluate(
    "dummy_most_frequent",
    Pipeline([
        ("prep", build_preprocessor()),
        ("clf", DummyClassifier(strategy="most_frequent"))
    ]),
    train, test, ALL_FEATURES
))

results.append(evaluate(
    "logreg",
    Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000))
    ]),
    train, test, ALL_FEATURES
))

# Separate leakage demonstration using the original raw extract
raw = pd.read_csv("data/raw/customers.csv", keep_default_na=False, na_values=[""]).drop_duplicates()
leak_train, leak_test = train_test_split(
    raw, test_size=0.20, stratify=raw[TARGET], random_state=42
)

leak_features = ALL_FEATURES + LEAKY_FEATURES

results.append(evaluate(
    "logreg_WITH_LEAK",
    Pipeline([
        ("prep", build_preprocessor(
            numeric=NUMERIC_FEATURES + LEAKY_FEATURES
        )),
        ("clf", LogisticRegression(max_iter=1000))
    ]),
    leak_train, leak_test, leak_features
))

with open("reports/baseline.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved reports/baseline.json")
print("TASK 4 COMPLETED")
