"""Step 2 - Feature preparation.

LOGIC
-----
* customer_id is only a label -> removed so the model cannot memorise customers.
* Numeric columns are standardised (mean 0, std 1) because distance/linear models
  (KNN, Logistic Regression) are sensitive to scale (watch hours 0-45 vs fee 9-18).
* Categorical columns are one-hot encoded (each category -> its own 0/1 column).
* Both steps live inside a ColumnTransformer that is placed in a Pipeline together
  with the classifier, so the scaler/encoder are *fitted on training data only*.
  This prevents data leakage and lets the saved model accept raw customer rows.
* handle_unknown="ignore" -> a new country/device at prediction time does not crash.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ID_COL, RANDOM_STATE, TARGET, TEST_SIZE

# Columns that are added later in the workflow and must never be fed to the model.
HELPER_COLS = ["tenure_bucket", "login_bucket", "churn_prob", "risk", "action", "segment",
               "segment_id", "expected_months", "value_at_risk"]


def split_xy(df: pd.DataFrame):
    """Return features X (without id/target/helper columns) and target y."""
    drop = [c for c in [ID_COL, TARGET, *HELPER_COLS] if c in df.columns]
    return df.drop(columns=drop), df[TARGET]


def build_preprocessor(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=["int64", "float64", "int32"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return pre, num_cols, cat_cols


def train_test(X, y):
    """Stratified split keeps the churn share identical in train and test."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
