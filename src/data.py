"""Step 1 - Data: create a demo dataset or load + validate a real one.

LOGIC
-----
Real customer data of a streaming company is confidential, so the project ships with
a *generator* that creates a customer table in the same structure as public Netflix
churn datasets. Churn is drawn from a logistic probability whose drivers (inactivity,
payment failures, low watch time, short tenure ...) mirror what industry studies report.
Because the generating rule is known, the project can be tested end to end.

To use real data, call load_data("your.csv") - it only needs the columns listed in
config.REQUIRED_COLUMNS.
"""
import numpy as np
import pandas as pd

from .config import PLAN_FEES, RANDOM_STATE, REQUIRED_COLUMNS, TARGET


def generate_dataset(n: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a synthetic customer-level subscription dataset (n rows)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"customer_id": [f"NFX{100000 + i}" for i in range(n)]})

    # ---- demographics and plan -------------------------------------------------
    df["age"] = np.clip(rng.normal(34, 11, n), 18, 70).round().astype(int)
    df["gender"] = rng.choice(["Male", "Female", "Other"], n, p=[0.48, 0.49, 0.03])
    df["country"] = rng.choice(["India", "USA", "UK", "Canada", "Germany", "Brazil", "Australia"],
                               n, p=[0.24, 0.22, 0.13, 0.10, 0.11, 0.12, 0.08])
    df["subscription_type"] = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.34, 0.40, 0.26])
    df["monthly_fee"] = df["subscription_type"].map(PLAN_FEES)
    df["payment_method"] = rng.choice(["Credit Card", "Debit Card", "UPI/Wallet", "Gift Card"],
                                      n, p=[0.34, 0.30, 0.26, 0.10])

    # ---- behaviour (right-skewed distributions are realistic for usage data) ----
    df["tenure_months"] = np.clip(rng.gamma(2.2, 9, n), 1, 72).round().astype(int)
    df["avg_watch_hours_week"] = np.clip(rng.gamma(3.0, 3.2, n), 0.2, 45).round(1)
    df["last_login_days"] = np.clip(rng.exponential(9, n), 0, 90).round().astype(int)
    df["num_profiles"] = rng.choice([1, 2, 3, 4, 5], n, p=[0.28, 0.30, 0.18, 0.16, 0.08])
    df["primary_device"] = rng.choice(["Smart TV", "Mobile", "Laptop", "Tablet"], n, p=[0.38, 0.34, 0.20, 0.08])
    df["support_tickets"] = np.clip(rng.poisson(1.1, n), 0, 8)
    df["payment_failures"] = np.clip(rng.poisson(0.5, n), 0, 5)
    df["genre_diversity"] = np.clip(rng.normal(5, 2, n), 1, 12).round().astype(int)
    df["recommendation_click_rate"] = np.clip(rng.beta(2.5, 4, n), 0, 1).round(2)
    df["discount_used"] = rng.choice([0, 1], n, p=[0.72, 0.28])
    df["downloads_per_month"] = np.clip(rng.poisson(5, n), 0, 40)

    # ---- churn mechanism: logistic model + non-linear interaction effects --------
    low_engage = ((df["avg_watch_hours_week"] < 6) & (df["last_login_days"] > 12)).astype(int)
    new_user = (df["tenure_months"] <= 6).astype(int)
    z = (-0.35
         + 0.070 * df["last_login_days"]                       # inactive -> leaves
         - 0.130 * df["avg_watch_hours_week"]                  # watches more -> stays
         - 0.045 * df["tenure_months"]                         # loyal over time
         + 0.70 * df["payment_failures"]                       # involuntary churn
         + 0.38 * df["support_tickets"]                        # dissatisfaction
         + 0.75 * (df["subscription_type"] == "Premium")       # expensive plan, high expectations
         + 0.25 * (df["subscription_type"] == "Standard")
         - 2.20 * df["recommendation_click_rate"]              # finds content it likes
         - 0.10 * df["genre_diversity"]
         - 0.60 * df["discount_used"]
         + 0.50 * (df["payment_method"] == "Gift Card")        # no recurring billing habit
         + 0.02 * (df["age"] - 34).abs()
         - 0.10 * df["num_profiles"]                           # household embedded in service
         + 1.30 * low_engage
         + 0.80 * new_user
         + 1.10 * (df["payment_failures"] >= 2)
         + 0.90 * ((df["avg_watch_hours_week"] < 3) & (df["tenure_months"] < 12))
         + 0.70 * ((df["support_tickets"] >= 3) & (df["subscription_type"] == "Premium"))
         + rng.normal(0, 0.35, n))                             # unexplained randomness
    prob = 1 / (1 + np.exp(-z))                                # sigmoid -> probability
    df[TARGET] = (rng.random(n) < prob).astype(int)            # Bernoulli draw
    return df


def validate_dataframe(df: pd.DataFrame) -> None:
    """Fail early with a clear message if the data is not usable."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target column 'churn' must contain only 0 and 1.")
    if df["customer_id"].duplicated().any():
        raise ValueError("customer_id must be unique.")


def load_data(path) -> pd.DataFrame:
    """Load a CSV, validate it and fill small gaps (median / most frequent value)."""
    df = pd.read_csv(path)
    validate_dataframe(df)
    num = df.select_dtypes(include="number").columns
    df[num] = df[num].fillna(df[num].median())          # median is robust to outliers
    for c in df.select_dtypes(include="object").columns.drop("customer_id"):
        df[c] = df[c].fillna(df[c].mode().iloc[0])
    return df
