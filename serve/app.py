import json
import os
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
model = joblib.load(MODEL_DIR / "churn_model.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())

THRESHOLD = float(metadata["decision_threshold"])
FEATURES = metadata["features"]
NUMERIC = [
    "tenure_months", "monthly_charges", "total_charges",
    "support_calls", "senior_citizen", "num_products", "last_login_days"
]
CATEGORICAL = ["contract", "internet_service", "payment_method"]

class Customer(BaseModel):
    customer_id: Optional[str] = None
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., gt=0, le=500)
    total_charges: Optional[float] = Field(None, ge=0)
    support_calls: int = Field(..., ge=0, le=50)
    senior_citizen: int = Field(..., ge=0, le=1)
    num_products: int = Field(..., ge=1, le=10)
    last_login_days: int = Field(..., ge=0, le=365)
    contract: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "None"]
    payment_method: Optional[Literal[
        "Electronic check", "Credit card", "Bank transfer", "Mailed check"
    ]] = None

class PredictRequest(BaseModel):
    customers: List[Customer] = Field(..., min_length=1, max_length=1000)

app = FastAPI(title="NorthStar Churn API", version="1.0.0")

def risk_band(p):
    if p >= 0.5:
        return "high"
    if p >= THRESHOLD:
        return "medium"
    return "low"

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": "1.0.0",
        "sklearn_runtime": sklearn.__version__
    }

@app.get("/model-info")
def model_info():
    return {
        "model_version": "1.0.0",
        "model_type": metadata["model_type"],
        "features": FEATURES,
        "decision_threshold": THRESHOLD,
        "training_rows": metadata["training_rows"],
        "test_rows": metadata["test_rows"],
        "holdout_metrics": metadata["holdout_metrics"]
    }

@app.post("/predict")
def predict(req: PredictRequest):
    records = [c.model_dump() for c in req.customers]
    ids = [r.pop("customer_id") for r in records]
    df = pd.DataFrame(records)

    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

    try:
        probabilities = model.predict_proba(df[FEATURES])[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    predictions = []
    for cid, probability in zip(ids, probabilities):
        p = float(probability)
        predictions.append({
            "customer_id": cid,
            "churn_probability": round(p, 4),
            "contact_customer": bool(p >= THRESHOLD),
            "risk_band": risk_band(p)
        })

    return {
        "model_version": "1.0.0",
        "threshold": THRESHOLD,
        "predictions": predictions
    }
