"""Streamlit dashboard for churn prediction.  Run:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from src.predict import EXAMPLE_CUSTOMER, predict_customer
from src.preprocessing import DATA_PATH, ROOT, load_data

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Telecom Customer Churn Predictor")

try:
    from src.predict import load_bundle
    load_bundle()
except FileNotFoundError:
    st.error("Model not found. Run `python -m src.train` and `python -m src.evaluate` first.")
    st.stop()

YES_NO = ["No", "Yes"]
INTERNET_OPTS = ["No", "Yes", "No internet service"]


def recommendations(c: dict) -> list[str]:
    """Rule-based retention ideas from the strongest churn associations in EDA."""
    recs = []
    if c["Contract"] == "Month-to-month":
        recs.append("Offer a discounted 1- or 2-year contract (2-year contracts churn ~3% vs ~43%).")
    if c["tenure"] <= 12:
        recs.append("New customer: run an onboarding check-in during the first year.")
    if c["PaymentMethod"] == "Electronic check":
        recs.append("Encourage automatic payment (bank transfer / credit card).")
    if c["InternetService"] != "No" and c["TechSupport"] == "No":
        recs.append("Offer a free Tech Support / Online Security trial.")
    if c["InternetService"] == "Fiber optic":
        recs.append("Review fiber pricing and service quality for this segment.")
    return recs or ["Low-risk profile: keep standard engagement."]


tab_predict, tab_perf, tab_data = st.tabs(["🔮 Predict", "📊 Model performance", "🗂️ Dataset insights"])

with tab_predict:
    with st.form("customer"):
        d = EXAMPLE_CUSTOMER
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", YES_NO)
            partner = st.selectbox("Partner", YES_NO)
            dependents = st.selectbox("Dependents", YES_NO)
        with c2:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, d["tenure"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", YES_NO, index=1)
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                      "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, d["MonthlyCharges"], step=0.5)
            total = st.number_input("Total charges ($)", 0.0, 9000.0, float(tenure * monthly), step=10.0,
                                    help="Defaults to tenure x monthly charges")
        with c3:
            st.subheader("Services")
            phone = st.selectbox("Phone service", YES_NO, index=1)
            lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            addons = {col: st.selectbox(label, INTERNET_OPTS) for col, label in [
                ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
                ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
                ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]}
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        if internet == "No":  # keep inputs consistent with how the data encodes it
            addons = {k: "No internet service" for k in addons}
        if phone == "No":
            lines = "No phone service"
        customer = {"gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner,
                    "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
                    "MultipleLines": lines, "InternetService": internet, **addons,
                    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
                    "MonthlyCharges": monthly, "TotalCharges": total}
        result = predict_customer(customer)
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn probability", f"{result['churn_probability']:.1%}")
        m2.metric("Prediction", "Will churn" if result["churn_prediction"] else "Will stay")
        m3.metric("Risk category", result["risk_category"])
        st.progress(result["churn_probability"])
        st.caption(f"Decision threshold = {result['threshold']:.3f} (chosen to maximise F1 in "
                   "cross-validation). Risk: Low < threshold ≤ Medium < 0.60 ≤ High.")
        st.subheader("Recommended actions")
        for r in recommendations(customer):
            st.write("•", r)

with tab_perf:
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        t = m["test_at_threshold"]
        st.write(f"**Final model:** {m['final_model']} · threshold {m['threshold']} · "
                 f"held-out test set of {m['test_size']} customers")
        cols = st.columns(6)
        for col, key in zip(cols, ["roc_auc", "average_precision", "recall", "precision", "f1", "accuracy"]):
            col.metric(key.replace("_", " ").title(), f"{t[key]:.3f}")
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(ROOT / "reports" / "model_comparison.csv"), hide_index=True)
        f1, f2 = st.columns(2)
        for col, name in zip([f1, f2, f1, f2], ["confusion_matrix", "feature_importance",
                                                  "roc_curves", "pr_curves"]):
            path = ROOT / "reports" / "figures" / f"{name}.png"
            if path.exists():
                col.image(str(path))
    else:
        st.info("Run `python -m src.evaluate` to generate the performance report.")

with tab_data:
    if DATA_PATH.exists():
        df = load_data()
        st.write(f"{len(df):,} customers · overall churn rate **{df['Churn'].mean():.1%}**")
        c1, c2 = st.columns(2)
        for i, col in enumerate(["Contract", "InternetService", "PaymentMethod", "TechSupport"]):
            (c1 if i % 2 == 0 else c2).write(f"**Churn rate by {col}**")
            (c1 if i % 2 == 0 else c2).bar_chart(df.groupby(col)["Churn"].mean())
        st.write("**Churn rate by tenure (months)**")
        bins = pd.cut(df["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
        st.bar_chart(df.groupby(bins, observed=True)["Churn"].mean())
        st.caption("These are associations, not causes.")
    else:
        st.info("Download the dataset into data/ to see visualisations (see README).")
