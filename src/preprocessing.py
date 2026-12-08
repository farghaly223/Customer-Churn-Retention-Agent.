"""
preprocessing.py
----------------
Loading, cleaning and preprocessing helpers for the Telco Customer Churn project.

Two separate ideas live here (keep them apart when you explain the project):

1. CLEANING (`clean_data`): fixes problems in the raw table using fixed rules
   that do NOT learn anything from the data (strip spaces, fix types, ...).
   It is safe to run on the whole dataset before splitting.

2. PREPROCESSING (`build_preprocessor`): scaling / encoding / imputing.
   These steps DO learn parameters (mean, std, categories, median), so they
   must be fitted on the TRAINING data only. We put them inside a scikit-learn
   Pipeline, which guarantees that.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Paths (relative to the project root, so the code works from any folder)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_clean.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

# ----------------------------------------------------------------------------
# Column definitions (taken from the real CSV, 21 columns)
# ----------------------------------------------------------------------------
ID_COL = "customerID"      # unique identifier -> no predictive value, dropped
TARGET_COL = "Churn"       # "Yes" / "No"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]   # scaled
BINARY_COLS = ["SeniorCitizen"]                               # already 0/1
CATEGORICAL_COLS = [                                          # one-hot encoded
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURE_COLS = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS  # 19 features


def load_raw_data(path=RAW_DATA_PATH):
    """Read the raw CSV exactly as it is (we never modify the raw file)."""
    return pd.read_csv(path)


def clean_data(df_raw):
    """
    Return a cleaned COPY of the raw data. The raw DataFrame is not modified.

    Cleaning steps (each one is justified in the notebook):
      1. Strip leading/trailing whitespace in all text columns.
      2. Convert TotalCharges from text to numbers. The 11 blank values
         (" ") become NaN, and because all of them belong to customers with
         tenure == 0 (brand-new, not billed yet) they are set to 0.0.
      3. Drop exact duplicate records (there are none in this file, but the
         check keeps the function safe for other versions of the data).
      4. Drop the customerID column.
    """
    df = df_raw.copy()

    # 1) whitespace: " " in TotalCharges is the visible symptom of this problem
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip()

    # 2) TotalCharges: text -> number; unparseable (blank) -> NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # A customer with 0 months of tenure has not been billed yet -> total is 0.
    # This is a fixed business rule, not something learned from the data.
    new_customer = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_customer, "TotalCharges"] = 0.0

    # 3) exact duplicate records (all columns identical, including the ID)
    df = df.drop_duplicates()

    # 4) identifier column
    df = df.drop(columns=[ID_COL])

    return df.reset_index(drop=True)


def split_features_target(df_clean):
    """Separate X (19 features) and y (1 = churned, 0 = stayed)."""
    X = df_clean[FEATURE_COLS].copy()
    y = (df_clean[TARGET_COL] == "Yes").astype(int)
    return X, y


def build_preprocessor():
    """
    ColumnTransformer that prepares the raw feature columns for the models.

    - numeric columns    : median imputation (safety net) + StandardScaler
    - SeniorCitizen      : already 0/1, passed through unchanged
    - categorical columns: OneHotEncoder (handle_unknown="ignore" so an unseen
                           category at prediction time does not crash)

    It is NOT fitted here. It is fitted later, inside a Pipeline, on the
    training data only (this prevents data leakage).
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_COLS),
        ("bin", "passthrough", BINARY_COLS),
        ("cat", categorical_pipe, CATEGORICAL_COLS),
    ])
