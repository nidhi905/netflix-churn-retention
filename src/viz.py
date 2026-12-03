"""Step 6 - Visualisation: every chart used in the README / report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from .config import FIG_DIR

RED, DARK, GREEN, AMBER = "#E50914", "#221F1F", "#2E7D32", "#F9A825"
sns.set_theme(style="whitegrid")


def _save(name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150)
    plt.close()


def eda_plots(df: pd.DataFrame):
    """Exploratory charts. Each answers one business question."""
    # 1. How imbalanced is churn?
    counts = df["churn"].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(["Retained", "Churned"], counts.values, color=[GREEN, RED])
    plt.title("Customers by churn status"); plt.ylabel("Customers")
    _save("01_churn_distribution.png")

    # 2-5. Churn rate for a driver, in buckets
    def rate_plot(series, title, xlabel, fname, order=None):
        r = (df.groupby(series, observed=True)["churn"].mean() * 100)
        if order is not None:
            r = r.reindex(order)
        plt.figure(figsize=(6, 4))
        sns.barplot(x=r.index.astype(str), y=r.values, color=RED)
        plt.title(title); plt.xlabel(xlabel); plt.ylabel("Churn rate (%)")
        _save(fname)

    rate_plot("subscription_type", "Churn rate by plan", "Plan", "02_churn_by_plan.png", ["Basic", "Standard", "Premium"])
    tenure = pd.cut(df["tenure_months"], [0, 6, 12, 24, 36, 72], labels=["0-6", "7-12", "13-24", "25-36", "37+"])
    rate_plot(tenure, "Churn rate by tenure", "Tenure (months)", "03_churn_by_tenure.png")
    login = pd.cut(df["last_login_days"], [-1, 3, 7, 14, 30, 90], labels=["0-3", "4-7", "8-14", "15-30", "30+"])
    rate_plot(login, "Churn rate by days since last login", "Days since last login", "04_churn_by_login.png")
    rate_plot("payment_failures", "Churn rate by payment failures", "Payment failures", "05_churn_by_payment_failures.png")

    # 6. Watch-time distribution
    plt.figure(figsize=(6, 4))
    sns.kdeplot(data=df, x="avg_watch_hours_week", hue="churn", fill=True, common_norm=False,
                palette={0: GREEN, 1: RED}, alpha=0.45)
    plt.title("Weekly watch hours: retained vs churned"); plt.xlabel("Hours per week")
    _save("06_watch_hours.png")

    # 7. Correlation heatmap
    num = df.select_dtypes(include=[np.number]).drop(columns=["monthly_fee"], errors="ignore")
    plt.figure(figsize=(8.5, 6.5))
    sns.heatmap(num.corr(), cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 6.5})
    plt.title("Correlation heatmap")
    _save("07_correlation_heatmap.png")


def model_plots(results, y_te, probs, best_name, best_pred, fitted):
    ax = results[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(
        kind="bar", figsize=(9, 4.5), width=0.8,
        color=[DARK, "#8D8D8D", "#B20710", RED, "#F5A3A8"])
    ax.set_ylim(0, 1); ax.set_title("Model comparison"); plt.xticks(rotation=15)
    _save("08_model_comparison.png")

    plt.figure(figsize=(6.5, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves")
    plt.legend(fontsize=8, loc="lower right")
    _save("09_roc_curves.png")

    cm = confusion_matrix(y_te, best_pred)
    plt.figure(figsize=(4.8, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False,
                xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"])
    plt.title(f"Confusion matrix - {best_name}"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    _save("10_confusion_matrix.png")

    rf = fitted["Random Forest"]
    names = [n.split("__", 1)[1] for n in rf.named_steps["pre"].get_feature_names_out()]
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    top = imp.head(12)
    plt.figure(figsize=(7, 5))
    plt.barh(top.index[::-1], top.values[::-1], color=RED)
    plt.title("Top 12 feature importances (Random Forest)")
    _save("11_feature_importance.png")
    return top


def business_plots(scored: pd.DataFrame):
    tier = scored["risk"].value_counts().reindex(["Low", "Medium", "High"])
    plt.figure(figsize=(5.5, 4))
    plt.bar(tier.index, tier.values, color=[GREEN, AMBER, RED])
    plt.title("Customers by risk tier"); plt.ylabel("Customers")
    _save("12_risk_tiers.png")

    colors = {"Loyal Long-Tenure": GREEN, "Engaged Regulars": "#1E88E5",
              "Basic-Plan Casuals": AMBER, "At-Risk Low Engagers": RED}
    plt.figure(figsize=(6.5, 4.5))
    for s, g in scored.groupby("segment"):
        plt.scatter(g["avg_watch_hours_week"], g["churn_prob"], s=8, alpha=0.5, label=s, color=colors[s])
    plt.xlabel("Average watch hours per week"); plt.ylabel("Predicted churn probability")
    plt.title("Customer segments (K-Means, k=4)"); plt.legend(fontsize=8, markerscale=2)
    _save("13_segments.png")
