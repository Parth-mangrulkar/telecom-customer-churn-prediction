"""Data loading, cleaning, feature engineering and the preprocessing pipeline.

Leakage rule: everything here that *learns* from data (scaler, encoder) lives
inside a ColumnTransformer, so it is fitted only on training folds. The
row-wise steps (type fixes, engineered features) learn nothing and are safe
to apply anywhere.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TARGET = "Churn"

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "num_services"]
CATEGORICAL_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                    "PaperlessBilling", "PaymentMethod"]
RAW_FEATURES = [c for c in NUMERIC_COLS if c != "num_services"] + CATEGORICAL_COLS


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV, drop the ID column and encode the target as 0/1."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See README -> Dataset.")
    df = pd.read_csv(path)
    df = df.drop(columns="customerID")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning + feature engineering (learns nothing -> no leakage).

    - TotalCharges arrives as text with blanks for tenure-0 customers. A blank
      means "not billed yet", so we fill it with tenure * MonthlyCharges
      (= 0 for new customers) instead of a statistical imputation.
    - num_services: how many add-on services the customer uses.
    """
    X = X.copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    X["TotalCharges"] = X["TotalCharges"].fillna(X["tenure"] * X["MonthlyCharges"])
    X["num_services"] = (X[SERVICE_COLS] == "Yes").sum(axis=1)
    return X


def split_data(df: pd.DataFrame, test_size=0.2):
    """Stratified hold-out split. Same seed everywhere -> same test set."""
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor() -> list:
    """Pipeline steps that turn raw columns into a numeric matrix.

    Returned as a list of steps so train.py can append any model to it.
    Scaling only matters for Logistic Regression; trees ignore it, and it is
    harmless for them.
    """
    columns = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    return [("features", FunctionTransformer(add_features)), ("columns", columns)]


if __name__ == "__main__":
    df = load_data()
    X = add_features(df.drop(columns=TARGET))
    print("shape:", df.shape)
    print("churn rate:", round(df[TARGET].mean(), 4))
    print("TotalCharges NaN after cleaning:", int(X["TotalCharges"].isna().sum()))
    print(X[["tenure", "MonthlyCharges", "TotalCharges", "num_services"]].describe().round(2))
    assert np.isfinite(X[NUMERIC_COLS]).all().all()
