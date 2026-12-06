"""
config.py
---------
Central configuration: paths, column lists, split settings, and (later) the
cost-framework assumptions. Change values here, not inside the notebook.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "Data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR = os.path.join(OUTPUTS_DIR, "plots")

RAW_DATA_FILE = os.path.join(
    DATA_DIR, "Customer Data - Data Science Assessment - Telecom Churn.csv"
)

# ---------------------------------------------------------------------------
# Reproducibility and split
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20   # share of the full population
VAL_SIZE = 0.20    # share of the full population

# ---------------------------------------------------------------------------
# Target and population
# ---------------------------------------------------------------------------
TARGET = "churn_flag"
STATUS_COL = "customer_status"
STATUS_MAP = {"Stayed": 0, "Churned": 1}   # "Joined" has no outcome yet

TENURE_COL = "tenure_in_months"
# "Joined" is tenure 1-3 and "Stayed" starts at 4, so any remaining customer
# with tenure <= 3 is a churner by construction. Model established customers only.
MIN_TENURE = 4

# ---------------------------------------------------------------------------
# Structural missingness: child columns are NaN when the parent service is "No"
# ---------------------------------------------------------------------------
SERVICE_DEPENDENT_COLS = {
    "internet_service": [
        "internet_type", "avg_monthly_gb_download", "streaming_tv",
        "streaming_movies", "streaming_music", "unlimited_data",
    ],
    "phone_service": ["multiple_lines", "avg_monthly_long_distance_charges"],
}
NO_SERVICE_LABEL = "No service"

# Columns counted in n_services (a "Yes" adds one)
SERVICE_COLS = [
    "phone_service", "multiple_lines", "internet_service", "streaming_tv",
    "streaming_movies", "streaming_music", "unlimited_data",
]

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age",
    "number_of_referrals",
    "tenure_in_months",
    "avg_monthly_long_distance_charges",
    "avg_monthly_gb_download",
    "monthly_rev",
    "refunds_per_month",
    "extra_data_per_month",
    "n_services",
]

CATEGORICAL_FEATURES = [
    "gender",
    "married",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "internet_type",
    "streaming_tv",
    "streaming_movies",
    "streaming_music",
    "unlimited_data",
    "payment_method",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Kept beside each split (joined by index) for the cost section, never as features
SIDE_COLS = ["churn_category", "churn_reason", "monthly_rev", "tenure_in_months", "total_revenue"]

# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
N_SPLITS = 5            # one StratifiedKFold shared by every model
XGB_SEARCH_ITER = 20    # RandomizedSearchCV iterations
TOP_FRACTION = 0.10     # top-decile lift

# Fixed color per model (validated categorical palette, slots 1-4). Same colors in every chart.
MODEL_COLORS = {
    "Logistic (L2)": "#257de0",
    "XGBoost": "#f47230",
    "XGB + sigmoid": "#00b894",
    "XGB + isotonic": "#f2a600",
}
MODEL_MARKERS = {"Logistic (L2)": "o", "XGBoost": "s", "XGB + sigmoid": "^", "XGB + isotonic": "D"}

# ---------------------------------------------------------------------------
# Cost framework assumptions (all illustrative; state them in the notebook)
# ---------------------------------------------------------------------------
HORIZON_MONTHS = 12
MARGINS = [0.35, 0.45, 0.55]     # 35% EBITDA-based, 55% incremental (network costs mostly fixed)
OFFER_COST = 100                 # $ per redeemed offer
FP_REDEMPTION_RATE = 0.50        # non-churners who get the offer and redeem it; churners redeem 100%

FLAT_SAVE_RATES = [0.10, 0.20, 0.30, 0.40]
BY_REASON = "by_reason"          # scenario label for the churn-reason save rates
SAVE_RATE_BY_CATEGORY = {"Price": 0.40, "Competitor": 0.35, "Dissatisfaction": 0.15, "Attitude": 0.10}
SAVE_RATE_BY_OTHER_REASON = {"Don't know": 0.15, "Moved": 0.0, "Deceased": 0.0}   # reasons inside "Other"

MIDDLE_MARGIN = 0.45
MIDDLE_SAVE_RATE = 0.25

THRESHOLDS = [round(0.05 + 0.01 * i, 2) for i in range(91)]   # 0.05 to 0.95
TOP_K_FRACTIONS = [0.10, 0.20]

# Never allowed into the feature matrix
LEAKY_OR_ID_COLS = [
    "customer_id", "customer_status", "churn_category", "churn_reason",
    "total_charges", "total_refunds", "total_extra_data_charges",
    "total_long_distance_charges", "total_revenue", "zip_code",
]
