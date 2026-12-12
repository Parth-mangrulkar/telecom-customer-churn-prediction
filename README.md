# 📉 Telecom Customer Churn Prediction

End-to-end machine learning project that predicts which telecom customers are likely to leave, explains the main churn drivers, and serves predictions through a Streamlit dashboard.

**Highlights:** leakage-free scikit-learn pipeline · 5 models compared with stratified 5-fold CV · threshold tuned on out-of-fold predictions · held-out test evaluation · permutation importance · NumPy logistic regression from scratch · tested Streamlit app.

---

## Problem statement

Customer churn (a customer cancelling their service) directly reduces recurring revenue, and acquiring a new customer usually costs more than retaining one. The goal is to estimate **P(churn | customer profile)** so a retention team can target at-risk customers before they leave.

- **Input:** customer demographics, account details (tenure, contract, billing, charges) and subscribed services.
- **Output:** churn probability, churn prediction (Yes/No at a tuned threshold) and a risk category (Low / Medium / High).

## Dataset

[IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers × 21 columns, target `Churn` (No 73.46% / Yes 26.54%).

Download it and place the CSV at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, or run:

```powershell
Invoke-WebRequest "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data\WA_Fn-UseC_-Telco-Customer-Churn.csv"
```

Data quality issues handled: `TotalCharges` stored as text with 11 blanks (all `tenure = 0`, filled with tenure × MonthlyCharges = 0); `customerID` dropped; 22 duplicate profiles with distinct IDs kept; class imbalance handled via stratification, PR-AUC model selection, class-weight search and threshold tuning.

## Technology stack

Python 3.11 · pandas · NumPy · scikit-learn · XGBoost · matplotlib · joblib · Streamlit · pytest

## Architecture

```mermaid
flowchart LR
    A[Raw CSV] --> B[load_data<br/>drop ID, target to 0/1]
    B --> C[Stratified split<br/>80% train / 20% test]
    C -->|train| D[Pipeline:<br/>add_features → Scaler + OneHot → Model]
    D --> E[GridSearchCV<br/>5-fold stratified, scoring = PR-AUC]
    E --> F[Select best model by CV PR-AUC]
    F --> G[Out-of-fold probabilities<br/>→ F1-optimal threshold]
    G --> H[(models/churn_model.joblib)]
    C -->|test, used once| I[evaluate.py<br/>metrics, curves, importance]
    H --> I
    H --> J[predict.py]
    J --> K[Streamlit app]
```

## Project structure

```
telecom-customer-churn-prediction/
├── data/                      # dataset (not committed)
├── notebooks/
│   └── churn_analysis.ipynb   # inspection, EDA, NumPy logistic regression from scratch
├── src/
│   ├── preprocessing.py       # loading, cleaning, feature engineering, preprocessing steps, split
│   ├── train.py               # CV tuning of 5 models, model + threshold selection, saving
│   ├── evaluate.py            # held-out test metrics, figures, importance, business impact
│   └── predict.py             # inference + risk category
├── models/                    # trained pipeline (generated, not committed)
├── reports/
│   ├── figures/               # EDA + evaluation plots
│   ├── cv_results.csv  model_comparison.csv  metrics.json  feature_importance.csv
├── tests/test_pipeline.py
├── docs/study_guide.md        # concepts, interview & GATE DA questions, exercises
├── app.py                     # Streamlit dashboard
├── requirements.txt  LICENSE  .gitignore  README.md
```

## Methodology

1. **Cleaning (row-wise, no learned statistics):** fix `TotalCharges`, engineer `num_services` (count of add-on services). These run inside the pipeline (`FunctionTransformer`), so the saved model accepts raw customer data.
2. **Split:** stratified 80/20 hold-out (`random_state=42`). The test set is untouched until final evaluation.
3. **Preprocessing:** `StandardScaler` on numeric columns, `OneHotEncoder(handle_unknown="ignore")` on categorical columns, inside a `ColumnTransformer`, so they are **re-fitted inside every CV fold** (no leakage).
4. **Models:** Dummy (baseline), Logistic Regression, Decision Tree, Random Forest, XGBoost. Each is tuned with `GridSearchCV` (stratified 5-fold, scoring = average precision). Class weighting (`class_weight` / `scale_pos_weight`, computed from the training split) is part of the search.
5. **Selection:** highest mean CV average precision → XGBoost.
6. **Threshold:** maximise F1 on out-of-fold training predictions (`cross_val_predict`) → **0.341**.
7. **Final evaluation:** held-out test set, used once.

## Installation

```powershell
git clone https://github.com/<your-username>/telecom-customer-churn-prediction.git
cd telecom-customer-churn-prediction
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
# then download the dataset into data/ (see Dataset)
```

## Usage

```powershell
python -m src.train       # tune models, save models/churn_model.joblib  (~1 min on a laptop CPU)
python -m src.evaluate    # test-set metrics + figures into reports/
python -m src.predict     # score an example customer
python -m pytest -q       # run tests
streamlit run app.py      # open http://localhost:8501
```

## Model comparison

Measured results (`reports/model_comparison.csv`). Train/CV/test ROC-AUC and average precision (AP); test classification metrics at the default 0.5 threshold.

| Model | Train ROC-AUC | CV ROC-AUC | Test ROC-AUC | Train AP | CV AP | Test AP | Test Recall@0.5 | Test F1@0.5 |
|---|---|---|---|---|---|---|---|---|
| **XGBoost** | 0.864 | **0.851** | **0.847** | 0.699 | **0.672** | **0.666** | 0.532 | 0.596 |
| Random Forest | 0.898 | 0.848 | 0.844 | 0.751 | 0.663 | 0.654 | 0.778 | 0.633 |
| Logistic Regression | 0.849 | 0.846 | 0.842 | 0.667 | 0.662 | 0.634 | 0.559 | 0.604 |
| Decision Tree | 0.866 | 0.831 | 0.829 | 0.685 | 0.633 | 0.630 | 0.511 | 0.563 |
| Dummy (prior) | 0.500 | 0.500 | 0.500 | 0.265 | 0.265 | 0.265 | 0.000 | 0.000 |

Best hyperparameters (CV): XGBoost `max_depth=2, n_estimators=400, learning_rate=0.03, scale_pos_weight=1`; Random Forest `max_depth=10, min_samples_leaf=10, class_weight=balanced`; Logistic Regression `C=1`; Decision Tree `max_depth=7, min_samples_leaf=50`. Random Forest's recall@0.5 is higher only because `class_weight=balanced` shifts its probabilities upward; ranking quality (AP/ROC-AUC) is what we compared.

**Observations:** the three strong models are within about 1 CV standard deviation (AP std ≈ 0.02), so Logistic Regression is a very competitive, more interpretable alternative. Random Forest shows the largest train–CV gap (AP 0.751 vs 0.663) → most variance/overfitting. CV estimates closely match test results → the validation protocol is reliable.

## Evaluation results: final model (XGBoost, threshold 0.341, test set n = 1,409)

| Metric | @ tuned threshold 0.341 | @ 0.5 |
|---|---|---|
| Accuracy | 0.773 | 0.808 |
| Precision | 0.555 | 0.677 |
| **Recall** | **0.733** | 0.532 |
| F1 | **0.631** | 0.596 |
| ROC-AUC | 0.847 | 0.847 |
| PR-AUC (AP) | 0.666 | 0.666 |

Confusion matrix @ 0.341: TN = 815, FP = 220, FN = 100, **TP = 274**. The model catches 274 of 374 churners (73%). Lowering the threshold from 0.5 trades some precision and accuracy for a large recall gain, which suits retention, where missing a churner usually costs more than an unneeded offer. Note the Dummy model scores 73.5% accuracy while catching no churners, which is why accuracy alone is misleading here.

| Confusion matrix | ROC curves | PR curves | Permutation importance |
|---|---|---|---|
| ![](reports/figures/confusion_matrix.png) | ![](reports/figures/roc_curves.png) | ![](reports/figures/pr_curves.png) | ![](reports/figures/feature_importance.png) |

## Business insights

**Main churn drivers** (permutation importance on the test set, drop in AP when the feature is shuffled): `tenure` 0.129, `Contract` 0.077, then `MonthlyCharges`, `TotalCharges`, `OnlineSecurity`, `TechSupport`, `InternetService` (each roughly 0.014–0.020).

**High-risk groups** (observed churn rate, full dataset; overall 26.5%):

| Group | Churn rate | Customers |
|---|---|---|
| Electronic check payment | 45.3% | 2,365 |
| Tenure ≤ 12 months | 47.4% | 2,186 |
| Month-to-month contract | 42.7% | 3,875 |
| Fiber optic internet | 41.9% | 3,096 |
| Senior citizens | 41.7% | 1,142 |
| No tech support (has internet) | 41.6% | 3,473 |
| Two-year contract (for contrast) | 2.8% | 1,695 |

**Retention strategies:** incentives to move month-to-month customers to 1–2-year contracts; first-year onboarding programme; nudges toward automatic payment; bundled/free-trial tech support and online security; review of fiber pricing and quality.

**Estimated impact (illustrative, test set of 1,409 customers).** *Assumptions:* each flagged customer receives an offer costing $50; 30% of true churners who receive it stay; a retained customer pays 12 more months of their current monthly charge. Under these assumptions, at threshold 0.341: 494 customers flagged, 274 churners reached, expected revenue retained ≈ **$74,894**, campaign cost $24,700, **net ≈ $50,194**. These figures depend entirely on the assumptions and should be validated with an A/B test.

**Association ≠ causation.** For example, fiber customers churn more, but that may reflect price, competition or customer type rather than fiber itself. Only a controlled experiment (e.g. randomly offering contract upgrades) can establish whether an intervention reduces churn.

## Screenshots

| Prediction | Model performance | Dataset insights |
|---|---|---|
| `reports/figures/app_predict.png` *(add screenshot)* | `reports/figures/app_performance.png` *(add screenshot)* | `reports/figures/app_data.png` *(add screenshot)* |

## Limitations

- Single snapshot, no time dimension: cannot predict *when* churn happens, and there is no out-of-time validation.
- Sample/fictional IBM dataset; results may not transfer to a real operator.
- No data on complaints, network quality, usage or competitor offers.
- Probabilities are not explicitly calibrated (no calibration curve check yet).
- Business impact uses assumed costs and success rates.
- Importance shows association, not causal effect; correlated features (tenure / TotalCharges) share importance.

## Future improvements

- Probability calibration check (`CalibrationDisplay`) and cost-based threshold selection.
- SHAP explanations per customer in the app.
- Survival analysis (time-to-churn).
- Uplift modelling to target customers who *respond* to offers.
- CI with GitHub Actions; Docker image; model monitoring for drift.

## License

MIT, see [LICENSE](LICENSE).
