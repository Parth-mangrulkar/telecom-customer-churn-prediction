"""Run:  python -m pytest -q"""
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.predict import EXAMPLE_CUSTOMER, MODEL_PATH, predict_customer, risk_category
from src.preprocessing import DATA_PATH, RAW_FEATURES, add_features, build_preprocessor, load_data, split_data

needs_data = pytest.mark.skipif(not DATA_PATH.exists(), reason="dataset not downloaded")
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")


def test_add_features_fills_blank_total_charges():
    row = {**EXAMPLE_CUSTOMER, "tenure": 0, "TotalCharges": " "}
    out = add_features(pd.DataFrame([row]))
    assert out.loc[0, "TotalCharges"] == 0
    assert out.loc[0, "num_services"] == 1  # only PhoneService == "Yes"


def test_risk_category():
    assert risk_category(0.10, 0.34) == "Low"
    assert risk_category(0.40, 0.34) == "Medium"
    assert risk_category(0.80, 0.34) == "High"


@needs_data
def test_split_is_stratified_and_disjoint():
    X_train, X_test, y_train, y_test = split_data(load_data())
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert X_train.index.intersection(X_test.index).empty


@needs_data
def test_pipeline_fits_on_raw_data():
    X_train, X_test, y_train, _ = split_data(load_data())
    pipe = Pipeline(build_preprocessor() + [("model", LogisticRegression(max_iter=1000))])
    pipe.fit(X_train[RAW_FEATURES], y_train)
    proba = pipe.predict_proba(X_test[RAW_FEATURES])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


@needs_model
def test_predict_customer():
    result = predict_customer(EXAMPLE_CUSTOMER)
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_prediction"] in (0, 1)
    with pytest.raises(ValueError):
        predict_customer({"tenure": 5})


@needs_model
def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()  # submit the form with default inputs
    assert not at.exception
    assert any(m.label == "Churn probability" for m in at.metric)
