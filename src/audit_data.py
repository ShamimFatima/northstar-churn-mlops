import json
import pandas as pd
from sklearn.metrics import roc_auc_score

RAW = "data/raw/customers.csv"
OUT = "data/processed/customers_clean.csv"

df = pd.read_csv(RAW, keep_default_na=False, na_values=[""])
initial_rows = len(df)

# Remove exact duplicate records
df = df.drop_duplicates().copy()

# Exclude identifiers, target and post-outcome leakage field
excluded = {"customer_id", "churn", "retention_call_made"}
features = [c for c in df.columns if c not in excluded]

# Screen individual numeric features for suspicious target leakage
leakage = []
for col in features:
    if pd.api.types.is_numeric_dtype(df[col]):
        values = df[[col, "churn"]].dropna()
        if values[col].nunique() > 1 and values["churn"].nunique() == 2:
            auc = roc_auc_score(values["churn"], values[col])
            score = max(auc, 1 - auc)
            if score >= 0.90:
                leakage.append({"feature": col, "single_feature_auc": round(score, 4)})

# Explicitly exclude known post-outcome field
df = df.drop(columns=["retention_call_made"])

# Save cleaned historical data
df.to_csv(OUT, index=False)

report = {
    "initial_rows": initial_rows,
    "rows_after_deduplication": len(df),
    "duplicate_rows_removed": initial_rows - len(df),
    "columns": list(df.columns),
    "missing_values": df.isna().sum().to_dict(),
    "churn_distribution": df["churn"].value_counts(normalize=True).round(4).to_dict(),
    "excluded_post_outcome_feature": "retention_call_made",
    "suspicious_numeric_features": leakage,
}

with open("reports/data_audit.json", "w") as f:
    json.dump(report, f, indent=2)

print("===== DATA AUDIT =====")
print(json.dumps(report, indent=2))

assert len(df) == 8000, f"Expected 8000 clean rows, got {len(df)}"
assert not df.duplicated().any()
assert "retention_call_made" not in df.columns
assert df["customer_id"].is_unique
assert df["churn"].notna().all()

print("\nTASK 2 PASSED")
