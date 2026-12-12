# Study Guide: Telecom Churn Project

Companion to the code. All numbers are measured results from this repo (`reports/`). Phase 1 concepts (statistics, entropy, boosting math, and so on) are summarised in §3 and §7.

---

## 1. Implementation walkthrough (stages 2–20)

Each stage lists: **What · Why · Code · Expected output · Common errors**.

### 2–5. Loading, inspection, cleaning, missing values
- **What:** `load_data()` reads the CSV, drops `customerID`, and maps `Churn` Yes/No → 1/0. `add_features()` converts `TotalCharges` to a number.
- **Why:** an ID has no predictive meaning (and can enable memorisation). `TotalCharges` has 11 blanks, all with `tenure = 0`. They mean "not billed yet", so we fill them with tenure × MonthlyCharges = 0. This is a rule, not a learned statistic, so it cannot leak test information.
- **Code:** `src/preprocessing.py` → `load_data`, `add_features`. Notebook §1–2.
- **Expected:** `python -m src.preprocessing` prints shape `(7043, 20)`, churn rate `0.2654` and `TotalCharges NaN after cleaning: 0`.
- **Errors:** `FileNotFoundError` → CSV missing or wrongly named in `data/`. `ValueError: could not convert string to float: ' '` → you called `astype(float)` instead of `pd.to_numeric(errors="coerce")`.

### 6–7. EDA and visualisation
- **What:** target balance; churn rate per category; numeric distributions split by churn; correlation heatmap.
- **Why:** understand the drivers and spot data issues before modelling. EDA on the full data is fine as long as no *fitted* modelling decision comes from the test rows.
- **Math:** churn rate per group = P(churn | group). Pearson r for the numeric columns.
- **Expected:** `reports/figures/churn_rate_by_category.png`, `numeric_distributions.png`, `correlation_heatmap.png`. Example: P(churn | Month-to-month) = 0.427 vs P(churn | Two year) = 0.028; corr(tenure, TotalCharges) = 0.826.
- **Errors:** blank notebook plots → use `plt.show()`. Kernel can't import `src` → the notebook's first cell adds the project root to `sys.path`.

### 8. Feature engineering
- **What:** `num_services` = count of "Yes" across 8 service columns.
- **Why:** a compact "engagement" signal. It is row-wise, so no leakage. Kept minimal on purpose: trees can learn tenure bins themselves.

### 9–10. Encoding and scaling
- **What:** `OneHotEncoder(handle_unknown="ignore")` for 15 categorical columns; `StandardScaler` for 5 numeric columns.
- **Why:** models need numbers. One-hot avoids implying an order (label encoding Contract as 0/1/2 would suggest a false ordering for LR). Scaling, z = (x − μ)/σ, matters for gradient-based and regularised LR; trees split on thresholds and are unaffected.
- **Errors:** `ValueError: Found unknown categories` → you forgot `handle_unknown="ignore"`.

### 11. Stratified train-test split
- **What:** 80/20 split, `stratify=y`, `random_state=42` → 5,634 train / 1,409 test.
- **Why:** both sets keep the 26.5% churn rate, and the fixed seed makes results reproducible. The test set is touched **once**, in `evaluate.py`.

### 12. Preprocessing pipeline
- **What:** `Pipeline([features → ColumnTransformer → model])`.
- **Why (leakage):** in `GridSearchCV`, the whole pipeline is re-fitted on each training fold, so scaler means and encoder categories never see the validation fold. The saved object takes **raw** customer rows, so the app cannot apply different preprocessing from training.

### 13–14. Training and hyperparameter tuning
- **What:** `GridSearchCV`, stratified 5-fold, `scoring` = 6 metrics, `refit="average_precision"`, `return_train_score=True`.
- **Why AP:** with 26.5% positives, AP focuses on how well churners are ranked; accuracy rewards predicting "No". `scale_pos_weight` = 2.769 is computed from **y_train only**.
- **Expected:** `python -m src.train` prints CV AP: Dummy 0.265, LR 0.662, DT 0.633, RF 0.663, XGB 0.672.
- **Errors:** very slow → lower `n_jobs` if RAM is tight, or shrink the grids. XGBoost warning about `use_label_encoder` → older xgboost; use the pinned version.

### 15–16. Evaluation and comparison
- `python -m src.evaluate` → `model_comparison.csv` (train / CV / test), `metrics.json`, figures. CV and test agree within about 0.01 → the protocol is trustworthy.

### 17. Threshold selection
- **What:** `cross_val_predict` gives out-of-fold probabilities on the train set. Pick the threshold that maximises F1 → **0.341**.
- **Why:** never tune the threshold on the test set (that is leakage too). Result: test recall rises from 0.532 to 0.733 and F1 from 0.596 to 0.631.

### 18. Model saving
- `joblib.dump({"pipeline", "threshold", "model_name"})`. Loading needs the same `src` package and library versions, which is why the versions are pinned.
- **Error:** `AttributeError: Can't get attribute 'add_features'` → run from the project root so `src` is importable.

### 19. Streamlit app
- `streamlit run app.py` → three tabs: Predict (form → probability, label, risk, recommendations), Model performance, Dataset insights.
- **Risk categories:** Low < threshold (0.341) ≤ Medium < 0.60 ≤ High.

### 20. Testing and GitHub
- `python -m pytest -q` → 6 tests, including a headless run of the app via `streamlit.testing.v1.AppTest`. Tests that need the data or the model are **skipped** when those files are missing (e.g. on a fresh clone).
- Upload commands: see §8.

---

## 2. The five algorithms

| Model | How it works | Why here | Pros | Cons |
|---|---|---|---|---|
| Dummy (prior) | Always outputs the training churn rate (0.265) | Baseline any real model must beat | Shows what "no learning" scores | Zero recall |
| Logistic Regression | σ(w·x + b), minimises BCE + L2 penalty | Interpretable odds ratios, strong linear baseline | Fast, calibrated, explainable | Linear decision boundary; needs scaling; correlated features make coefficients unstable |
| Decision Tree | Greedy splits that minimise Gini impurity | Human-readable rules | No scaling needed, handles interactions | High variance; overfits without depth/leaf limits |
| Random Forest | Bagging + random feature subsets, averaged | Reduces tree variance | Robust, little tuning | Larger and slower; largest train–CV gap here |
| XGBoost | Sequential trees fit gradients of the log loss, with L2 leaf regularisation | Usually strongest on tabular data | Highest CV AP (0.672); regularised | Many hyperparameters; less interpretable |

---

## 3. Metrics with this project's real confusion matrix

Test set at threshold 0.341: **TP = 274, FP = 220, FN = 100, TN = 815** (n = 1,409).

| Metric | Formula | Value |
|---|---|---|
| Accuracy | (TP+TN)/n | (274+815)/1409 = **0.773** |
| Precision | TP/(TP+FP) | 274/494 = **0.555** (of flagged customers, 55% really churn) |
| Recall (TPR) | TP/(TP+FN) | 274/374 = **0.733** (we catch 73% of churners) |
| F1 | 2PR/(P+R) | 2·0.555·0.733/(0.555+0.733) = **0.631** |
| Specificity | TN/(TN+FP) | 815/1035 = 0.787 |
| FPR | FP/(FP+TN) | 220/1035 = 0.213 |
| ROC-AUC | Area under TPR vs FPR = P(score of a random churner > score of a random non-churner) | **0.847** |
| PR-AUC / AP | Σ (Rₙ − Rₙ₋₁)·Pₙ | **0.666** (random baseline = prevalence 0.265) |

**Why accuracy misleads:** the Dummy model has 73.5% accuracy and 0% recall. When positives are rare, accuracy is dominated by the majority class. ROC-AUC can also look optimistic under imbalance, because the large TN count keeps FPR low; PR-AUC reacts more directly to false positives among the flagged customers.

---

## 4. 20 technical interview questions

1. **Why PR-AUC over accuracy for model selection?** With 26.5% positives, always predicting "stay" gives 73.5% accuracy. PR-AUC measures how well churners are ranked and ignores the abundant TNs.
2. **What is data leakage? Give two examples you prevented.** Information the model would not have at prediction time leaking into training. (a) The scaler and encoder are fitted inside CV folds via the Pipeline. (b) The threshold is chosen on out-of-fold training predictions, not on the test set.
3. **Why stratify the split?** It keeps the class ratio the same in train, test and every fold, which reduces variance in the metric estimates.
4. **How did you handle the blank TotalCharges?** All 11 had tenure 0, so I filled them by rule (tenure × MonthlyCharges = 0) instead of mean imputation. That is a domain-correct value and learns nothing from the data.
5. **Why not SMOTE?** Class weights and threshold tuning address the imbalance without synthetic rows. Where used, SMOTE must sit inside the CV pipeline (imblearn) or it leaks.
6. **class_weight vs threshold tuning?** Weights change the loss during training (and shift probabilities); threshold tuning changes only the decision rule. Here CV chose `scale_pos_weight=1` for XGBoost, and the threshold did the work.
7. **Why did you choose threshold 0.341?** It maximises F1 on out-of-fold predictions. In production you would minimise expected cost (missed churner vs wasted offer).
8. **Explain ROC-AUC intuitively.** The probability that a random churner gets a higher score than a random non-churner.
9. **Why scale for LR but not trees?** LR uses gradient descent and an L2 penalty, both sensitive to feature scale. Trees split on thresholds, which are invariant to monotone transformations.
10. **Bagging vs boosting?** Bagging trains models in parallel on bootstrap samples and reduces variance. Boosting trains models in sequence on the previous errors and reduces bias.
11. **What does `max_depth=2` in your XGBoost imply?** Each tree captures at most 2-way feature interactions. Many shallow trees with a low learning rate generalised best (smallest train–CV gap).
12. **How do you detect overfitting?** Compare train vs CV scores. Random Forest train AP 0.751 vs CV 0.663 shows the largest gap; XGBoost 0.699 vs 0.672.
13. **Why is the Dummy classifier useful?** It sets the floor. AP 0.265 equals the prevalence, so any model must beat it.
14. **Permutation vs impurity importance?** Permutation measures the drop in a metric when a feature is shuffled. It is model-agnostic and computed on held-out data, while impurity importance is biased toward high-cardinality features. Both share credit between correlated features (tenure / TotalCharges).
15. **What does `handle_unknown="ignore"` do?** An unseen category at inference becomes an all-zero vector instead of raising an error.
16. **How would you deploy and monitor this?** Serve the saved pipeline behind an API or Streamlit; log inputs and predictions; monitor feature drift (PSI) and realised churn; retrain on a schedule.
17. **Is the model's churn probability calibrated?** Not verified yet. Next step: a reliability diagram / Brier score, plus `CalibratedClassifierCV` if needed.
18. **Correlation vs causation in your insights?** Fiber users churn more, but price or competition may be the cause. Proving it needs an A/B test or uplift modelling.
19. **Why GridSearchCV with `refit`?** It evaluates every parameter combination with CV, then retrains the best one on the full training set for use as the final estimator.
20. **What would you improve first?** A cost-based threshold, a calibration check, SHAP explanations, and time-based validation once timestamps are available.

---

## 5. 10 GATE DA practice questions

1. P(churn) = 0.3, P(M2M | churn) = 0.8, P(M2M | stay) = 0.4. Find P(churn | M2M).
   **Ans:** P(M2M) = 0.24 + 0.28 = 0.52 → 0.24/0.52 = **0.4615**.
2. Entropy (base 2) of a node with 3 positives and 1 negative?
   **Ans:** −0.75 log₂0.75 − 0.25 log₂0.25 = 0.311 + 0.5 = **0.811**.
3. Gini impurity of a node with three classes in equal proportion?
   **Ans:** 1 − 3(1/3)² = **0.667**.
4. σ'(z) at z = 0?
   **Ans:** σ(1 − σ) = 0.5 × 0.5 = **0.25**.
5. Sample variance of {2, 4, 6, 8}?
   **Ans:** mean 5; squared deviations sum to 20; 20/(4−1) = **6.667**.
6. Bootstrap of size n = 3: probability that a specific point is never drawn?
   **Ans:** (2/3)³ = **8/27 ≈ 0.296**. As n → ∞ it tends to e⁻¹ ≈ 0.368.
7. 5-fold CV over a grid of 4 hyperparameter values: how many fits, including the final refit?
   **Ans:** 4 × 5 + 1 = **21**.
8. TP = 40, FP = 10, FN = 20. Find precision, recall and F1.
   **Ans:** P = 0.8, R = 0.667, F1 = 2(0.8)(0.667)/1.467 = **0.727**.
9. BCE loss for y = 0 with p̂ = 0.8?
   **Ans:** −ln(1 − 0.8) = −ln 0.2 = **1.609**.
10. Logistic regression with w = (2, −1), b = −1. Find P(y=1) at x = (1, 1).
    **Ans:** z = 2 − 1 − 1 = 0 → σ(0) = **0.5**, so the point lies on the decision boundary.

---

## 6. 5 coding exercises

1. **Cost-based threshold:** with cost(FN) = $500 and cost(FP) = $50, choose the threshold that minimises total cost on out-of-fold predictions. Compare it with 0.341.
2. **Calibration:** plot `CalibrationDisplay.from_estimator` for LR and XGBoost on the test set and compute the Brier score. Does `CalibratedClassifierCV(method="isotonic")` help?
3. **Regularised NumPy LR:** add an L2 penalty (λ/2n)‖w‖² to the from-scratch model in the notebook, derive the new gradient, and check that it matches sklearn with `C = 1/λ`.
4. **New feature:** add `tenure_bucket` or `charges_per_service` inside `add_features`, retrain, and report the change in CV AP with its std. Is the change bigger than the noise?
5. **Leakage demo:** fit the `StandardScaler` + `OneHotEncoder` on the *full* dataset before CV and compare CV scores. Explain why the difference is small here, and when it would be large (e.g. target encoding, feature selection).

---

## 7. GATE DA connections

| Concept in project | GATE DA syllabus area |
|---|---|
| Churn rate per group, Bayes | Probability: conditional probability, Bayes' theorem |
| Mean / median / variance, correlation | Descriptive statistics, correlation |
| Gradient Xᵀ(p̂ − y), standardisation | Linear algebra (matrix-vector products) |
| BCE minimisation, convexity, gradient descent | Calculus and optimisation |
| Logistic regression, decision trees, bias-variance, k-fold CV | Machine learning (supervised learning) |
| Random forest, XGBoost | Beyond the core syllabus but standard in interviews |

---

## 8. GitHub repository

**Description:** End-to-end telecom churn prediction: leakage-free scikit-learn/XGBoost pipeline, CV model comparison, threshold tuning, business insights and a Streamlit dashboard.

**Topics:** `machine-learning` `data-science` `churn-prediction` `customer-churn` `classification` `scikit-learn` `xgboost` `streamlit` `python` `eda` `imbalanced-data` `telecom`

**Upload (PowerShell).** Note: your home folder `C:\Users\PARTH` is itself a git repo, so initialise a separate repo *inside* the project:

```powershell
cd C:\Users\PARTH\Desktop\projects\telecom-customer-churn-prediction
git init -b main
git add .
git status              # confirm data/*.csv, models/*.joblib and .venv are NOT listed
git commit -m "Telecom customer churn prediction: pipeline, models, evaluation, Streamlit app"
# Option A (GitHub CLI):
gh repo create telecom-customer-churn-prediction --public --source . --push
# Option B: create an empty repo on github.com, then:
git remote add origin https://github.com/<your-username>/telecom-customer-churn-prediction.git
git push -u origin main
```

**Streamlit Community Cloud (free, optional):** the app needs the model file. Either commit `models/churn_model.joblib` (remove that line from `.gitignore`; the file is small) or train at startup. Then deploy from share.streamlit.io and point it at `app.py`.

---

## 9. Project completion checklist

- [x] Environment with pinned dependencies (`requirements.txt`)
- [x] Dataset downloaded, inspected, quality issues documented
- [x] Cleaning by rule (TotalCharges), no leakage
- [x] EDA figures saved to `reports/figures/`
- [x] Stratified hold-out split + stratified 5-fold CV
- [x] Preprocessing inside `Pipeline` / `ColumnTransformer`
- [x] 5 models tuned and compared (train / CV / test)
- [x] NumPy logistic regression from scratch, checked against sklearn
- [x] Threshold chosen on out-of-fold training predictions
- [x] Test set used once; metrics, curves and importance reported
- [x] Business insights with stated assumptions
- [x] Model saved; `predict.py` inference
- [x] Streamlit app (tested headlessly)
- [x] 6 passing tests
- [x] README with Mermaid diagram and real results
- [ ] Add app screenshots to `reports/figures/` and README
- [ ] Push to GitHub; add description and topics
- [ ] (Optional) Deploy on Streamlit Community Cloud

---

## 10. Resume bullet points (numbers are measured in this repo)

- Built an end-to-end customer churn prediction pipeline on the IBM Telco dataset (7,043 customers) using scikit-learn and XGBoost. I compared 5 models with stratified 5-fold cross-validation inside leakage-free preprocessing pipelines, and the selected XGBoost model reached **0.847 ROC-AUC and 0.73 recall** on a held-out test set after tuning the decision threshold on out-of-fold predictions.
- Turned model output into business action. I identified the main churn drivers with permutation importance (tenure, contract type) and estimated campaign value under explicitly stated cost assumptions. I also deployed an interactive Streamlit dashboard for real-time churn risk scoring, covered by automated pytest tests.
