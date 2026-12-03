"""Step 4 - Evaluation metrics.

LOGIC
-----
Accuracy alone is misleading when only ~20% of customers churn (a model that always
says "retained" would already score ~80%). So we report:
  precision = of customers we flag, how many really leave  (cost of false alarms)
  recall    = of customers who really leave, how many we catch (cost of lost customers)
  F1        = harmonic mean of the two
  ROC-AUC   = threshold-free ranking quality
"""
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1-Score": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, prob),
    }
