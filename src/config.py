"""Central configuration. Every 'magic number' of the project lives here so it can
be changed in one place and explained in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "netflix_customer_churn.csv"
SCORED_DATA_PATH = DATA_DIR / "netflix_scored_customers.csv"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
RESULTS_PATH = REPORTS_DIR / "results.json"

RANDOM_STATE = 42          # fixed seed -> identical results on every run
TEST_SIZE = 0.20           # 80:20 train/test split
CV_FOLDS = 5               # stratified k-fold cross-validation

TARGET = "churn"           # 1 = customer cancelled, 0 = retained
ID_COL = "customer_id"     # identifier: never given to the model

# Probability thresholds used to turn a score into a business-friendly tier.
HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.30

# Assumptions for the retention-campaign simulation (change to real company values).
OFFER_COST_USD = 3.50      # cost of one retention offer
OFFER_SUCCESS_RATE = 0.30  # share of targeted customers who accept and stay
RETAINED_MONTHS = 12       # months of revenue saved when an offer works

PLAN_FEES = {"Basic": 8.99, "Standard": 13.99, "Premium": 17.99}

REQUIRED_COLUMNS = [
    "customer_id", "age", "gender", "country", "subscription_type", "monthly_fee",
    "payment_method", "tenure_months", "avg_watch_hours_week", "last_login_days",
    "num_profiles", "primary_device", "support_tickets", "payment_failures",
    "genre_diversity", "recommendation_click_rate", "discount_used",
    "downloads_per_month", "churn",
]
