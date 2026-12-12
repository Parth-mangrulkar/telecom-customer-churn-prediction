"""Inference with the saved pipeline (preprocessing + model in one object).

Usage:
    python -m src.predict                      # scores an example customer
    from src.predict import predict_customer   # use from code / app
"""
from functools import lru_cache

import joblib
import pandas as pd

from src.preprocessing import RAW_FEATURES, ROOT

MODEL_PATH = ROOT / "models" / "churn_model.joblib"
HIGH_RISK = 0.60


@lru_cache(maxsize=1)
def load_bundle(path=MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError("No trained model. Run: python -m src.train")
    return joblib.load(path)


def risk_category(proba: float, threshold: float) -> str:
    """Low below the decision threshold, High from 0.60 up, Medium in between."""
    if proba >= max(HIGH_RISK, threshold):
        return "High"
    return "Medium" if proba >= threshold else "Low"


def predict_customer(customer: dict) -> dict:
    """Score one customer given raw feature values (same format as the CSV)."""
    missing = set(RAW_FEATURES) - set(customer)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    bundle = load_bundle()
    proba = float(bundle["pipeline"].predict_proba(pd.DataFrame([customer])[RAW_FEATURES])[0, 1])
    return {"churn_probability": proba,
            "churn_prediction": int(proba >= bundle["threshold"]),
            "risk_category": risk_category(proba, bundle["threshold"]),
            "threshold": bundle["threshold"]}


EXAMPLE_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.0, "TotalCharges": 150.0,
}

if __name__ == "__main__":
    print(predict_customer(EXAMPLE_CUSTOMER))
