"""Central configuration: paths, feature lists, seeds and business assumptions.

Every script imports from here so that training, serving, batch scoring and
monitoring cannot silently disagree about the feature space.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "telco_churn.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
DATA_MD5 = "3b0bfab28a8101b4e4fdd08025a5c235"

SEED = 42
TEST_SIZE = 0.20   # fraction of the full data
VAL_SIZE = 0.20    # fraction of the full data  -> 60/20/20 split

ID_COL = "customerID"
TARGET = "Churn"

# 'gender' is deliberately excluded: churn rate is 26.9% (F) vs 26.2% (M), so it
# adds no signal but would make retention offers depend on a protected attribute.
CATEGORICAL = [
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
NUMERIC_RAW = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED = ["avg_monthly_spend", "charge_delta", "n_addons"]
NUMERIC = NUMERIC_RAW + ENGINEERED
INPUT_COLUMNS = CATEGORICAL + NUMERIC_RAW          # what callers must supply
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]

# ---- Business assumptions (illustrative; varied in a sensitivity analysis) ----
OFFER_COST = 60.0          # USD cost of one retention offer (~ one month's bill)
OFFER_SUCCESS = 0.30       # P(offer prevents churn | customer would have churned)
VALUE_HORIZON_MONTHS = 12  # months of revenue kept if a churner is retained

MIN_PRECISION = 0.60       # operating constraint used for Recall@Precision
