"""Streamlit dashboard.  Run:  streamlit run app/streamlit_app.py

The app contains NO machine-learning logic: it only calls functions from src/
(single responsibility - easy to test and to replace the UI later).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config as C
from src.models import load_model
from src.retention import roi_simulation, score_customer

st.set_page_config(page_title="Netflix Churn & Retention", page_icon="🎬", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_scored():
    return pd.read_csv(C.SCORED_DATA_PATH)


@st.cache_data
def get_results():
    return json.loads(C.RESULTS_PATH.read_text())


if not (C.MODEL_PATH.exists() and C.SCORED_DATA_PATH.exists() and C.RESULTS_PATH.exists()):
    # First start on a fresh server (e.g. Streamlit Community Cloud): build everything once (~1 min).
    with st.spinner("First start: generating data and training models (about a minute)..."):
        from src.train import run
        run()

model, scored, results = get_model(), get_scored(), get_results()
st.title("🎬 Netflix Customer Churn Analytics & Retention Optimization")
page = st.sidebar.radio("Page", ["Overview", "Predict a customer", "High-risk customers", "Campaign ROI simulator"])

# ---------------------------------------------------------------- Overview
if page == "Overview":
    best = next(m for m in results["metrics"] if m["Model"] == results["best_model"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{results['rows']:,}")
    c2.metric("Churn rate", f"{results['churn_rate']:.1%}")
    c3.metric(f"ROC-AUC ({results['best_model']})", f"{best['ROC-AUC']:.3f}")
    c4.metric("High-risk customers", f"{results['risk_counts'].get('High', 0):,}")
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(results["metrics"]).set_index("Model"), use_container_width=True)
    left, right = st.columns(2)
    left.image(str(C.FIG_DIR / "02_churn_by_plan.png"), caption="Churn rate by plan")
    right.image(str(C.FIG_DIR / "11_feature_importance.png"), caption="What drives churn")
    left.image(str(C.FIG_DIR / "04_churn_by_login.png"), caption="Inactivity vs churn")
    right.image(str(C.FIG_DIR / "13_segments.png"), caption="Customer segments")

# ---------------------------------------------------------------- Predict
elif page == "Predict a customer":
    st.write("Enter a customer profile; the saved pipeline scales/encodes it and returns the churn risk.")
    c1, c2, c3 = st.columns(3)
    plan = c1.selectbox("Subscription plan", list(C.PLAN_FEES))
    pay = c1.selectbox("Payment method", ["Credit Card", "Debit Card", "UPI/Wallet", "Gift Card"])
    country = c1.selectbox("Country", ["India", "USA", "UK", "Canada", "Germany", "Brazil", "Australia"])
    device = c1.selectbox("Primary device", ["Smart TV", "Mobile", "Laptop", "Tablet"])
    tenure = c2.slider("Tenure (months)", 1, 72, 12)
    watch = c2.slider("Avg watch hours / week", 0.0, 45.0, 8.0)
    login = c2.slider("Days since last login", 0, 90, 5)
    rec = c2.slider("Recommendation click rate", 0.0, 1.0, 0.3)
    fails = c3.slider("Payment failures", 0, 5, 0)
    tickets = c3.slider("Support tickets", 0, 8, 1)
    genres = c3.slider("Genres watched", 1, 12, 5)
    profiles = c3.slider("Profiles on account", 1, 5, 2)
    profile = {"age": 30, "gender": "Female", "country": country, "subscription_type": plan,
               "monthly_fee": C.PLAN_FEES[plan], "payment_method": pay, "tenure_months": tenure,
               "avg_watch_hours_week": watch, "last_login_days": login, "num_profiles": profiles,
               "primary_device": device, "support_tickets": tickets, "payment_failures": fails,
               "genre_diversity": genres, "recommendation_click_rate": rec, "discount_used": 0,
               "downloads_per_month": 4}
    if st.button("Predict churn risk", type="primary"):
        prob, tier, action = score_customer(model, profile)
        a, b = st.columns(2)
        a.metric("Churn probability", f"{prob:.1%}")
        b.metric("Risk tier", tier)
        st.progress(min(max(prob, 0.0), 1.0))
        st.info(f"Suggested retention action: **{action}**")

# ---------------------------------------------------------------- High-risk list
elif page == "High-risk customers":
    tiers = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High"])
    plans = st.multiselect("Plan", sorted(scored["subscription_type"].unique()),
                           default=sorted(scored["subscription_type"].unique()))
    view = scored[scored["risk"].isin(tiers) & scored["subscription_type"].isin(plans)]
    view = view.sort_values("churn_prob", ascending=False)
    cols = ["customer_id", "subscription_type", "tenure_months", "avg_watch_hours_week", "last_login_days",
            "payment_failures", "support_tickets", "churn_prob", "risk", "segment", "action"]
    st.write(f"{len(view):,} customers")
    st.dataframe(view[cols].round(3), use_container_width=True)
    st.download_button("Download as CSV", view[cols].to_csv(index=False), "high_risk_customers.csv", "text/csv")
    st.bar_chart(view["action"].value_counts())

# ---------------------------------------------------------------- ROI simulator
else:
    st.write("Change the assumptions to see whether a retention campaign on the High-risk tier pays off.")
    cost = st.slider("Cost per offer (USD)", 0.5, 20.0, C.OFFER_COST_USD, 0.5)
    succ = st.slider("Offer success rate", 0.05, 0.90, C.OFFER_SUCCESS_RATE, 0.05)
    months = st.slider("Months of revenue saved", 1, 24, C.RETAINED_MONTHS)
    r = roi_simulation(scored, cost, succ, months)
    a, b, c, d = st.columns(4)
    a.metric("Customers targeted", r["high_count"])
    b.metric("Campaign cost", f"${r['campaign_cost']:,.0f}")
    c.metric("Revenue saved", f"${r['revenue_saved']:,.0f}")
    d.metric("Net gain / ROI", f"${r['net_gain']:,.0f}", f"{r['roi_pct']:.0f}%")
