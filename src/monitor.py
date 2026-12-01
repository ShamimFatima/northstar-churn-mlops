import json
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from features import ALL_FEATURES, CATEGORICAL_FEATURES

PSI_MODERATE = 0.10
PSI_MAJOR = 0.20
PRED_SHIFT_LIMIT = 0.05
BATCH = "data/incoming/batch_2024_07.csv"


def psi_categorical(ref, cur):
    ref = pd.Series(ref).astype(object)
    cur = pd.Series(cur).astype(object)
    ref = ref.where(ref.notna(), "__missing__").astype(str)
    cur = cur.where(cur.notna(), "__missing__").astype(str)
    cats = sorted(set(ref) | set(cur))
    r = np.clip(ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), 1e-6, None)
    c = np.clip(cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), 1e-6, None)
    return float(np.sum((c-r) * np.log(c/r)))


def psi_numeric(ref, cur, bins=10):
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("PSI requires non-empty data")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return psi_categorical(ref, cur)

    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, bins=edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c-r) * np.log(c/r)))


def feature_psi(ref, cur):
    if ref.name in CATEGORICAL_FEATURES or ref.dropna().nunique() <= 10:
        return psi_categorical(ref, cur), "categorical"
    return psi_numeric(ref, cur), "binned"


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def main():
    with open("models/metadata.json") as f:
        meta = json.load(f)

    model = joblib.load("models/churn_model.joblib")
    ref = read_csv("data/processed/train.csv")
    batch = read_csv(BATCH)

    missing = set(ALL_FEATURES) - set(batch.columns)
    if missing:
        sys.exit(f"Missing batch columns: {sorted(missing)}")

    # Use held-out test data for reference prediction statistics.
    test_path = Path("data/processed/test.csv")
    reference_predictions_data = read_csv(test_path) if test_path.exists() else ref

    for name, frame in [("reference", reference_predictions_data), ("batch", batch)]:
        missing = set(ALL_FEATURES) - set(frame.columns)
        if missing:
            sys.exit(f"Missing {name} columns: {sorted(missing)}")

    print(f"Feature drift: reference={len(ref)}, batch={len(batch)}")
    features = {}

    for col in ALL_FEATURES:
        psi, method = feature_psi(ref[col], batch[col])
        status = "MAJOR" if psi >= PSI_MAJOR else "MODERATE" if psi >= PSI_MODERATE else "OK"
        features[col] = {"psi": round(psi, 4), "method": method, "status": status}
        print(f"{col:18s} PSI={psi:.3f} [{method}] {status}")

    threshold = float(meta["decision_threshold"])
    ref_proba = model.predict_proba(reference_predictions_data[ALL_FEATURES])[:, 1]
    proba = model.predict_proba(batch[ALL_FEATURES])[:, 1]

    ref_mean = float(ref_proba.mean())
    batch_mean = float(proba.mean())
    ref_contact_rate = float((ref_proba >= threshold).mean())
    contact_rate = float((proba >= threshold).mean())

    print("\nPrediction drift")
    print(f"Reference mean={ref_mean:.3f}; batch mean={batch_mean:.3f}; delta={batch_mean-ref_mean:+.3f}")
    print(f"Contact rate: reference={ref_contact_rate:.3f}; batch={contact_rate:.3f}")

    scored = batch[["customer_id"]].copy()
    scored["churn_probability"] = proba.round(4)
    scored["contact_customer"] = proba >= threshold
    scored.to_csv("data/incoming/batch_2024_07_scored.csv", index=False)

    major = [k for k, v in features.items() if v["status"] == "MAJOR"]
    recommendation = "RETRAIN_RECOMMENDED" if major or abs(batch_mean-ref_mean) > PRED_SHIFT_LIMIT else "NO_ACTION"

    report = {
        "model_version": meta.get("model_version", "1.0.0"),
        "batch": BATCH,
        "rows": len(batch),
        "features": features,
        "prediction": {
            "reference_mean": round(ref_mean, 4),
            "batch_mean": round(batch_mean, 4),
            "reference_contact_rate": round(ref_contact_rate, 4),
            "batch_contact_rate": round(contact_rate, 4)
        },
        "major_drift_features": major,
        "recommendation": recommendation
    }

    Path("reports").mkdir(exist_ok=True)
    Path("run").mkdir(exist_ok=True)

    with open("reports/drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

    sample = json.loads(batch.head(3).to_json(orient="records"))
    with open("run/batch_sample_request.json", "w") as f:
        json.dump({"customers": sample}, f, indent=2)

    print("\nRecommendation:", recommendation)
    print("Major drift:", major)
    print("Saved drift report and scored batch")


if __name__ == "__main__":
    main()
