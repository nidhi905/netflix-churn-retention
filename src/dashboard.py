"""Step 7 - Interactive HTML dashboard (reports/dashboard.html).

LOGIC
-----
After training, every number the dashboard shows is computed from the *real* model
outputs and packed into one JSON payload that is embedded in a single HTML file
(charts are drawn by Chart.js). The file needs no server: double-click to open it.

The What-if tab scores a customer *inside the browser*. Gradient Boosting cannot be
exported to JavaScript easily, so the browser uses the trained Logistic Regression
(coefficients exported below; ROC-AUC is almost identical). `scorer_probability`
re-implements the same maths in Python and is unit-tested against scikit-learn.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from .config import (HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, OFFER_COST_USD, OFFER_SUCCESS_RATE,
                     PLAN_FEES, REPORTS_DIR, RETAINED_MONTHS)

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def export_scorer(lr_pipeline) -> dict:
    """Export scaler statistics, category lists and coefficients of the Logistic Regression pipeline."""
    pre, clf = lr_pipeline.named_steps["pre"], lr_pipeline.named_steps["clf"]
    num_cols = list(pre.transformers_[0][2]); cat_cols = list(pre.transformers_[1][2])
    scaler, enc = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    coef = clf.coef_[0]
    n = len(num_cols)
    numeric = {c: {"mean": float(scaler.mean_[i]), "scale": float(scaler.scale_[i]), "coef": float(coef[i])}
               for i, c in enumerate(num_cols)}
    cats, pos = {}, n
    for c, cs in zip(cat_cols, enc.categories_):
        cats[c] = {str(v): float(coef[pos + j]) for j, v in enumerate(cs)}
        pos += len(cs)
    return {"intercept": float(clf.intercept_[0]), "numeric": numeric, "categorical": cats}


def scorer_probability(scorer: dict, profile: dict) -> float:
    """Pure-python twin of the JavaScript scorer (used by tests)."""
    z = scorer["intercept"]
    for c, p in scorer["numeric"].items():
        z += (float(profile[c]) - p["mean"]) / p["scale"] * p["coef"]
    for c, table in scorer["categorical"].items():
        z += table.get(str(profile[c]), 0.0)
    return float(1 / (1 + np.exp(-z)))


def _rate(df, key):
    return {str(k): round(float(v) * 100, 1) for k, v in df.groupby(key, observed=True)["churn"].mean().items()}


def build_payload(scored: pd.DataFrame, results: pd.DataFrame, y_te, probs: dict, best: str,
                  best_pred, top_features: pd.Series, fitted: dict) -> dict:
    df = scored.copy()
    df["tenure_bucket"] = pd.cut(df["tenure_months"], [0, 6, 12, 24, 36, 72], labels=["0-6", "7-12", "13-24", "25-36", "37+"])
    df["login_bucket"] = pd.cut(df["last_login_days"], [-1, 3, 7, 14, 30, 90], labels=["0-3", "4-7", "8-14", "15-30", "30+"])
    num = df.select_dtypes(include=[np.number]).drop(columns=["monthly_fee", "churn_prob", "segment_id"], errors="ignore")
    corr = num.corr()["churn"].drop("churn").sort_values()

    roc = {}
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
        roc[name] = {"fpr": np.round(fpr[idx], 4).tolist(), "tpr": np.round(tpr[idx], 4).tolist()}

    tiers = {}
    for t in ["Low", "Medium", "High"]:
        g = df[df["risk"] == t]
        tiers[t] = {"customers": int(len(g)), "avg_prob": round(float(g["churn_prob"].mean()), 3),
                    "actual_churn": round(float(g["churn"].mean() * 100), 1),
                    "monthly_revenue": round(float(g["monthly_fee"].sum()), 2)}
    seg = df.groupby("segment").agg(customers=("churn", "size"), avg_prob=("churn_prob", "mean"),
                                    churn=("churn", "mean"), watch=("avg_watch_hours_week", "mean"),
                                    tenure=("tenure_months", "mean"), login=("last_login_days", "mean"),
                                    fee=("monthly_fee", "mean")).round(3).reset_index()
    seg["churn"] = (seg["churn"] * 100).round(1)
    high = df[df["risk"] == "High"]
    cols = ["customer_id", "subscription_type", "tenure_months", "avg_watch_hours_week", "last_login_days",
            "payment_failures", "support_tickets", "churn_prob", "risk", "segment", "action", "monthly_fee"]
    top = df.sort_values("churn_prob", ascending=False).head(300)[cols].round(3)
    churned = df[df["churn"] == 1]
    return {
        "kpi": {"customers": int(len(df)), "churn_rate": round(float(df["churn"].mean() * 100), 1),
                "churned": int(df["churn"].sum()), "best_model": best,
                "best_auc": float(results.loc[best, "ROC-AUC"]), "best_acc": float(results.loc[best, "Accuracy"]),
                "high_risk": int(len(high)), "annual_loss": round(float(churned["monthly_fee"].sum() * 12), 2),
                "monthly_revenue": round(float(df["monthly_fee"].sum()), 2)},
        "eda": {"plan": _rate(df, "subscription_type"), "tenure": _rate(df, "tenure_bucket"),
                "login": _rate(df, "login_bucket"), "payfail": _rate(df, "payment_failures"),
                "country": _rate(df, "country"), "tickets": _rate(df, "support_tickets"),
                "payment_method": _rate(df, "payment_method"), "device": _rate(df, "primary_device")},
        "corr": {k: round(float(v), 3) for k, v in corr.items()},
        "metrics": results.reset_index().round(4).to_dict(orient="records"),
        "roc": roc, "confusion": confusion_matrix(y_te, best_pred).tolist(),
        "importance": {k: round(float(v), 4) for k, v in top_features.items()},
        "tiers": tiers, "segments": seg.to_dict(orient="records"),
        "actions": df[df["risk"] != "Low"]["action"].value_counts().to_dict(),
        "roi": {"high_count": int(len(high)), "high_fee_sum": round(float(high["monthly_fee"].sum()), 2),
                "cost": OFFER_COST_USD, "success": OFFER_SUCCESS_RATE, "months": RETAINED_MONTHS},
        "thresholds": {"high": HIGH_RISK_THRESHOLD, "medium": MEDIUM_RISK_THRESHOLD},
        "plan_fees": PLAN_FEES, "customers": top.to_dict(orient="records"),
        "scorer": export_scorer(fitted["Logistic Regression"]),
    }


def write_dashboard(payload: dict, path=REPORTS_DIR / "dashboard.html") -> Path:
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(payload, default=str))
    Path(path).write_text(html, encoding="utf-8")
    return Path(path)
