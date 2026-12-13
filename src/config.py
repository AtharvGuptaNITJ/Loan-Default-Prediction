"""Project configuration, paths, feature schemas, and business risk thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "credit_risk_dataset.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"
CLEANING_SUMMARY_PATH = PROCESSED_DATA_DIR / "cleaning_summary.json"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODELS_COMPARISON_PATH = MODELS_DIR / "all_models_comparison.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_REPORT_PATH = REPORTS_DIR / "metrics_report.json"
EVALUATION_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.md"

DATASET_URL = (
    "https://raw.githubusercontent.com/PhilChodrow/ml-notes/"
    "main/data/credit-risk/credit_risk_dataset.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_COL = "loan_status"

RAW_NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

RAW_CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

RAW_FEATURE_COLUMNS = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

GRADE_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}

# Portfolio & business assumptions for threshold optimization and expected loss simulation
# Typical consumer unsecured lending parameters:
# - Loss Given Default (LGD): ~75% of loan principal lost on default
# - Net Interest Margin yield factor on performing loan (simplified 1-year equivalent): ~100% of interest rate
LOSS_GIVEN_DEFAULT = 0.75
FALSE_POSITIVE_OPPORTUNITY_COST_RATIO = 0.12  # avg net profit foregone on a declined good loan

RISK_TIERS = [
    ("Low Risk", 0.0, 0.20, "Auto-Approve"),
    ("Moderate Risk", 0.20, 0.45, "Standard Review / Approve with Conditions"),
    ("High Risk", 0.45, 0.70, "Manual Underwriting Review"),
    ("Very High Risk", 0.70, 1.01, "Decline / High Collateral Required"),
]
