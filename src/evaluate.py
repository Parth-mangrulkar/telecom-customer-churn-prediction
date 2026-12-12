"""Final evaluation on the held-out TEST set (used once, after model selection).

Outputs (reports/):
  metrics.json, model_comparison.csv, feature_importance.csv
  figures/confusion_matrix.png, roc_curves.png, pr_curves.png, feature_importance.png

Run:  python -m src.evaluate
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")  # no GUI needed; just write PNGs
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.preprocessing import RANDOM_STATE, ROOT, load_data, split_data

FIG_DIR = ROOT / "reports" / "figures"


def classification_metrics(y, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "average_precision": average_precision_score(y, proba),
    }


def business_impact(y, proba, threshold, monthly_charges, offer_cost=50.0,
                    success_rate=0.30, months_saved=12) -> dict:
    """Rough retention-campaign value. All three parameters are ASSUMPTIONS.

    Each flagged customer gets an offer costing `offer_cost`. A true churner
    who accepts (prob `success_rate`) stays `months_saved` more months.
    """
    flagged = proba >= threshold
    tp = flagged & (y == 1)
    saved_revenue = success_rate * months_saved * monthly_charges[tp].sum()
    cost = offer_cost * flagged.sum()
    return {"assumptions": {"offer_cost": offer_cost, "success_rate": success_rate,
                            "months_saved": months_saved},
            "customers_flagged": int(flagged.sum()), "churners_caught": int(tp.sum()),
            "churners_total": int((y == 1).sum()),
            "expected_revenue_saved": round(float(saved_revenue), 2),
            "campaign_cost": round(float(cost), 2),
            "net_value": round(float(saved_revenue - cost), 2)}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split_data(load_data())
    bundle = joblib.load(ROOT / "models" / "churn_model.joblib")
    models = joblib.load(ROOT / "models" / "all_models.joblib")
    cv = pd.read_csv(ROOT / "reports" / "cv_results.csv").set_index("model")
    final_name, threshold = bundle["model_name"], bundle["threshold"]

    # ---- Comparison table: train vs CV vs test (all at threshold 0.5) ----
    rows = []
    for name, pipe in models.items():
        tr = classification_metrics(y_train, pipe.predict_proba(X_train)[:, 1], 0.5)
        te = classification_metrics(y_test, pipe.predict_proba(X_test)[:, 1], 0.5)
        rows.append({"model": name,
                     "train_roc_auc": tr["roc_auc"], "cv_roc_auc": cv.loc[name, "cv_roc_auc"],
                     "test_roc_auc": te["roc_auc"],
                     "train_ap": tr["average_precision"],
                     "cv_ap": cv.loc[name, "cv_average_precision"],
                     "test_ap": te["average_precision"],
                     "test_accuracy": te["accuracy"], "test_precision": te["precision"],
                     "test_recall": te["recall"], "test_f1": te["f1"]})
    comparison = pd.DataFrame(rows).sort_values("cv_ap", ascending=False).round(4)
    comparison.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    # ---- Final model on test set at the CV-chosen threshold ----
    final = bundle["pipeline"]
    proba = final.predict_proba(X_test)[:, 1]
    at_t = classification_metrics(y_test, proba, threshold)
    at_05 = classification_metrics(y_test, proba, 0.5)
    cm = confusion_matrix(y_test, proba >= threshold)
    impact = business_impact(y_test.to_numpy(), proba, threshold,
                             X_test["MonthlyCharges"].to_numpy())

    # ---- Permutation importance on raw columns (interpretation only) ----
    perm = permutation_importance(final, X_test, y_test, scoring="average_precision",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean,
                                "std": perm.importances_std})
                  .sort_values("importance", ascending=False).round(4))
    importance.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)

    metrics = {"final_model": final_name, "threshold": round(threshold, 4),
               "test_size": int(len(y_test)), "test_at_threshold": at_t, "test_at_0.5": at_05,
               "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                    "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
               "business_impact_test_set": impact}
    metrics = json.loads(json.dumps(metrics, default=float))
    for k in ("test_at_threshold", "test_at_0.5"):
        metrics[k] = {m: round(v, 4) for m, v in metrics[k].items()}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- Figures ----
    ConfusionMatrixDisplay(cm, display_labels=["Stay", "Churn"]).plot(cmap="Blues", colorbar=False)
    plt.title(f"{final_name} - test set (threshold={threshold:.2f})")
    plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight"); plt.close()

    for Display, fname, title in [(RocCurveDisplay, "roc_curves.png", "ROC curves (test)"),
                                  (PrecisionRecallDisplay, "pr_curves.png", "Precision-Recall curves (test)")]:
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, pipe in models.items():
            Display.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
        ax.set_title(title)
        fig.savefig(FIG_DIR / fname, dpi=120, bbox_inches="tight"); plt.close(fig)

    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(6, 4))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#3b6ea5")
    plt.xlabel("Drop in average precision when shuffled")
    plt.title("Permutation importance (test set)")
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=120, bbox_inches="tight"); plt.close()

    print(json.dumps(metrics, indent=2))
    print(importance.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
