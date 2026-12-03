"""Unit + integration tests.  Run:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.data import generate_dataset, validate_dataframe
from src.features import build_preprocessor, split_xy, train_test
from src.models import get_models, train_and_compare
from src.retention import (retention_action, risk_tier, roi_simulation, score_customer, score_dataframe,
                           segment_customers)


@pytest.fixture(scope="module")
def df():
    return generate_dataset(1500, seed=7)


# ---------------- data ----------------
def test_shape_and_columns(df):
    assert df.shape == (1500, 19)
    validate_dataframe(df)


def test_no_missing_and_unique_ids(df):
    assert df.isna().sum().sum() == 0
    assert df["customer_id"].is_unique


def test_target_is_binary_and_imbalanced(df):
    assert set(df["churn"].unique()) == {0, 1}
    assert 0.05 < df["churn"].mean() < 0.50


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate_dataset(300, seed=1), generate_dataset(300, seed=1))


def test_validation_rejects_bad_data(df):
    with pytest.raises(ValueError):
        validate_dataframe(df.drop(columns=["tenure_months"]))
    bad = df.copy(); bad.loc[0, "churn"] = 5
    with pytest.raises(ValueError):
        validate_dataframe(bad)


# ---------------- features ----------------
def test_split_is_stratified(df):
    X, y = split_xy(df)
    assert "customer_id" not in X and "churn" not in X
    X_tr, X_te, y_tr, y_te = train_test(X, y)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert len(X_tr) + len(X_te) == len(df)


def test_preprocessor_column_types(df):
    X, _ = split_xy(df)
    _, num, cat = build_preprocessor(X)
    assert (len(num), len(cat)) == (12, 5)


# ---------------- retention rules ----------------
def test_risk_tier_boundaries():
    assert [risk_tier(0.1), risk_tier(0.3), risk_tier(0.45), risk_tier(0.6), risk_tier(0.9)] == \
           ["Low", "Medium", "Medium", "High", "High"]


def test_retention_action_priority():
    base = {"risk": "High", "payment_failures": 0, "last_login_days": 0, "support_tickets": 0}
    assert "Payment" in retention_action({**base, "payment_failures": 2, "last_login_days": 40})
    assert "Re-engagement" in retention_action({**base, "last_login_days": 25})
    assert "call-back" in retention_action({**base, "support_tickets": 3})
    assert "discount" in retention_action(base).lower()
    assert "Loyalty" in retention_action({**base, "risk": "Low", "payment_failures": 5})


def test_roi_math():
    d = pd.DataFrame({"risk": ["High", "High", "Low"], "monthly_fee": [10.0, 20.0, 99.0]})
    r = roi_simulation(d, cost_per_offer=5, success_rate=0.5, months=10)
    assert r["high_count"] == 2
    assert r["campaign_cost"] == 10.0
    assert r["revenue_saved"] == 150.0          # (10+20) * 10 months * 0.5
    assert r["net_gain"] == 140.0


# ---------------- end-to-end ----------------
@pytest.fixture(scope="module")
def trained(df):
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test(X, y)
    pre, _, _ = build_preprocessor(X)
    res, fitted, probs = train_and_compare(pre, X_tr, X_te, y_tr, y_te)
    return df, X, res, fitted


def test_all_models_trained_and_beat_random(trained):
    _, _, res, _ = trained
    assert set(res.index) == set(get_models())
    assert (res["ROC-AUC"] > 0.65).all()


def test_scoring_dataframe_and_segments(trained):
    df, X, res, fitted = trained
    best = fitted[res["ROC-AUC"].idxmax()]
    s = segment_customers(score_dataframe(best, df, X))
    assert s["churn_prob"].between(0, 1).all()
    assert set(s["risk"]) <= {"Low", "Medium", "High"}
    assert s["segment"].nunique() == 4


def test_single_customer_scoring_and_unseen_category(trained):
    df, X, res, fitted = trained
    model = fitted[res["ROC-AUC"].idxmax()]
    risky = X.iloc[0].to_dict()
    risky.update(last_login_days=60, avg_watch_hours_week=0.5, payment_failures=4, tenure_months=2)
    loyal = X.iloc[0].to_dict()
    loyal.update(last_login_days=0, avg_watch_hours_week=30, payment_failures=0, tenure_months=60,
                 recommendation_click_rate=0.9)
    p_risky, _, _ = score_customer(model, risky)
    p_loyal, _, _ = score_customer(model, loyal)
    assert p_risky > p_loyal
    p_unseen, _, _ = score_customer(model, {**loyal, "country": "Japan"})   # must not crash
    assert 0 <= p_unseen <= 1


# ---------------- dashboard scorer ----------------
def test_browser_scorer_matches_sklearn(df):
    from sklearn.pipeline import Pipeline
    from src.dashboard import export_scorer, scorer_probability
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test(X, y)
    pre, _, _ = build_preprocessor(X)
    lr = Pipeline([("pre", pre), ("clf", get_models()["Logistic Regression"])]).fit(X_tr, y_tr)
    sc = export_scorer(lr)
    sk = lr.predict_proba(X_te)[:, 1]
    mine = np.array([scorer_probability(sc, r) for r in X_te.to_dict(orient="records")])
    assert np.abs(sk - mine).max() < 1e-9
