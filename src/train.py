"""Train and tune 5 models with stratified CV on the TRAINING split only.

Outputs:
  models/churn_model.joblib  -> final pipeline + threshold + metadata (used by app)
  models/all_models.joblib   -> every tuned pipeline (used by evaluate.py)
  reports/cv_results.csv     -> CV comparison table

Run:  python -m src.train
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_recall_curve, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.preprocessing import RANDOM_STATE, ROOT, build_preprocessor, load_data, split_data

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SCORING = {"average_precision": "average_precision", "roc_auc": "roc_auc",
           "f1": "f1", "recall": "recall", "accuracy": "accuracy",
           # zero_division=0: Dummy never predicts churn, so precision is 0/0
           "precision": make_scorer(precision_score, zero_division=0)}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def model_grid(neg_pos_ratio: float) -> dict:
    """Model + small hyperparameter grid. Keys of grids are prefixed 'model__'."""
    return {
        "Dummy": (DummyClassifier(strategy="prior"), {}),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 20, 50],
             "model__class_weight": [None, "balanced"]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [1, 5, 10],
             "model__class_weight": [None, "balanced"]},
        ),
        "XGBoost": (
            XGBClassifier(tree_method="hist", eval_metric="logloss", subsample=0.8,
                          colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [100, 200, 400], "model__max_depth": [2, 3, 5],
             "model__learning_rate": [0.03, 0.1],
             "model__scale_pos_weight": [1, round(neg_pos_ratio, 3)]},
        ),
    }


def choose_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 on out-of-fold training predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])  # last P/R point has no threshold


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = split_data(load_data())
    ratio = (y_train == 0).sum() / (y_train == 1).sum()  # computed on TRAIN only
    print(f"train={len(X_train)} test={len(X_test)} neg/pos ratio (train)={ratio:.3f}")

    fitted, rows = {}, []
    for name, (estimator, grid) in model_grid(ratio).items():
        start = time.time()
        pipe = Pipeline(build_preprocessor() + [("model", estimator)])
        search = GridSearchCV(pipe, grid or {"model__strategy": ["prior"]}, scoring=SCORING,
                              refit="average_precision", cv=CV, n_jobs=-1,
                              return_train_score=True)
        search.fit(X_train, y_train)
        i = search.best_index_
        r = search.cv_results_
        row = {"model": name, "best_params": json.dumps({k.replace("model__", ""): v
                                                          for k, v in search.best_params_.items()})}
        for m in SCORING:
            row[f"cv_{m}"] = r[f"mean_test_{m}"][i]
            row[f"cv_{m}_std"] = r[f"std_test_{m}"][i]
            row[f"train_{m}"] = r[f"mean_train_{m}"][i]
        rows.append(row)
        fitted[name] = search.best_estimator_
        print(f"{name:<18} CV AP={row['cv_average_precision']:.4f} "
              f"(+/-{row['cv_average_precision_std']:.4f}) ROC-AUC={row['cv_roc_auc']:.4f} ({time.time() - start:.1f}s) {row['best_params']}")

    cv_table = pd.DataFrame(rows).sort_values("cv_average_precision", ascending=False)
    cv_table.to_csv(REPORTS_DIR / "cv_results.csv", index=False)

    # Final model = best mean CV average precision (test set is NOT consulted).
    best_name = cv_table.iloc[0]["model"]
    best = fitted[best_name]
    oof = cross_val_predict(best, X_train, y_train, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    threshold = choose_threshold(y_train, oof)
    print(f"\nSelected model: {best_name} | threshold={threshold:.3f} "
          f"| OOF F1 at threshold={f1_score(y_train, oof >= threshold):.4f} "
          f"vs at 0.5={f1_score(y_train, oof >= 0.5):.4f}")

    joblib.dump({"pipeline": best, "threshold": threshold, "model_name": best_name},
                MODELS_DIR / "churn_model.joblib")
    joblib.dump(fitted, MODELS_DIR / "all_models.joblib")
    print("Saved models/churn_model.joblib and reports/cv_results.csv")


if __name__ == "__main__":
    main()
