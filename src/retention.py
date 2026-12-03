"""Step 5 - Retention optimisation: risk tiers, actions, segments and ROI.

LOGIC
-----
Predicting churn only pays off if the company *acts* on it, and acts cheaply.

1. risk_tier        probability -> Low / Medium / High (thresholds in config).
2. retention_action rule engine that targets the *cause* of risk, checked in priority order:
                      payment failures  (fixable, involuntary churn)
                      long inactivity   (needs re-engagement)
                      many support tickets (needs human care)
                      otherwise         (price-sensitive -> targeted offer)
3. segment_customers K-Means groups customers with similar behaviour so marketing
                    can run different campaigns per group.
4. roi_simulation   compares campaign cost with the revenue saved, so the budget is justified.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import (HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, OFFER_COST_USD, OFFER_SUCCESS_RATE,
                     RANDOM_STATE, RETAINED_MONTHS)

TIERS = ["Low", "Medium", "High"]
SEGMENT_NAMES = ["Loyal Long-Tenure", "Engaged Regulars", "Basic-Plan Casuals", "At-Risk Low Engagers"]


def risk_tier(p: float) -> str:
    if p >= HIGH_RISK_THRESHOLD:
        return "High"
    if p >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def retention_action(row) -> str:
    """`row` needs: risk, payment_failures, last_login_days, support_tickets."""
    if row["risk"] == "Low":
        return "Loyalty rewards and new-release alerts"
    if row["payment_failures"] >= 2:
        return "Payment recovery reminder and alternate payment option"
    if row["last_login_days"] >= 20:
        return "Re-engagement email with personalised titles"
    if row["support_tickets"] >= 3:
        return "Priority customer-care call-back"
    return "Targeted discount or plan-downgrade offer"


def score_customer(model, profile: dict):
    """Score ONE customer (dict of raw features) -> (probability, tier, action)."""
    prob = float(model.predict_proba(pd.DataFrame([profile]))[:, 1][0])
    tier = risk_tier(prob)
    return prob, tier, retention_action({**profile, "risk": tier})


def score_dataframe(model, df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Add churn_prob, risk and action columns for every customer."""
    out = df.copy()
    out["churn_prob"] = model.predict_proba(X)[:, 1]
    out["risk"] = out["churn_prob"].apply(risk_tier)
    out["action"] = out.apply(retention_action, axis=1)
    return out


def segment_customers(df: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """K-Means on standardised behaviour + risk columns; clusters named by average risk."""
    cols = ["tenure_months", "avg_watch_hours_week", "last_login_days", "monthly_fee", "churn_prob"]
    out = df.copy()
    labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(
        StandardScaler().fit_transform(out[cols]))
    out["segment_id"] = labels
    order = out.groupby("segment_id")["churn_prob"].mean().sort_values().index.tolist()
    names = {sid: SEGMENT_NAMES[i] for i, sid in enumerate(order)}
    out["segment"] = out["segment_id"].map(names)
    return out


def roi_simulation(df: pd.DataFrame, cost_per_offer: float = OFFER_COST_USD,
                   success_rate: float = OFFER_SUCCESS_RATE, months: int = RETAINED_MONTHS) -> dict:
    """Campaign on the High tier: cost = offers sent; benefit = successful saves x fee x months."""
    high = df[df["risk"] == "High"]
    spend = cost_per_offer * len(high)
    saved = float((high["monthly_fee"] * months * success_rate).sum())
    net = saved - spend
    return {"high_count": int(len(high)), "campaign_cost": round(float(spend), 2),
            "revenue_saved": round(saved, 2), "net_gain": round(net, 2),
            "roi_pct": round(net / spend * 100, 1) if spend else 0.0}
