"""Data cleaning, domain feature engineering, and scikit-learn preprocessing."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLEANING_SUMMARY_PATH,
    GRADE_ORDER,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    TARGET_COL,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)
from src.data_collection import load_raw_dataset, validate_schema

NUMERIC_MODEL_FEATURES = [
    "person_age",
    "person_income",
    "log_person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "loan_to_income_calc",
    "estimated_annual_interest",
    "interest_to_income_ratio",
    "cb_person_cred_hist_length",
    "emp_to_age_ratio",
    "cred_hist_to_age_ratio",
    "loan_grade_ordinal",
    "cb_default_flag",
]

CATEGORICAL_MODEL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
]


def clean_raw_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean historical loan records by removing duplicates and impossible values."""
    validate_schema(df, require_target=True)
    cleaned = df.copy()

    initial_rows = int(len(cleaned))
    duplicate_rows = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Remove records with implausible age (> 100 or < 18)
    invalid_age_mask = (cleaned["person_age"] > 100) | (cleaned["person_age"] < 18)
    invalid_age_rows = int(invalid_age_mask.sum())
    cleaned = cleaned.loc[~invalid_age_mask].reset_index(drop=True)

    # Replace impossible employment lengths (> 60 yrs or longer than working age) with NaN for imputation
    invalid_emp_mask = (
        (cleaned["person_emp_length"] > 60)
        | (cleaned["person_emp_length"] < 0)
        | (cleaned["person_emp_length"] > (cleaned["person_age"] - 14))
    )
    invalid_emp_count = int(invalid_emp_mask.sum())
    cleaned.loc[invalid_emp_mask, "person_emp_length"] = np.nan

    # Ensure non-negative income and valid loan_percent_income
    cleaned["person_income"] = cleaned["person_income"].clip(lower=1.0)
    cleaned["loan_amnt"] = cleaned["loan_amnt"].clip(lower=1.0)
    cleaned["loan_percent_income"] = cleaned["loan_percent_income"].clip(lower=0.0, upper=1.0)

    # Normalize string categories cleanly
    for col in ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]:
        cleaned[col] = cleaned[col].astype(str).str.strip().str.upper()

    summary: Dict[str, Any] = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicate_rows,
        "invalid_age_rows_removed": invalid_age_rows,
        "invalid_emp_length_nullified": invalid_emp_count,
        "final_rows": int(len(cleaned)),
        "missing_values_before_imputation": {
            col: int(cleaned[col].isna().sum()) for col in cleaned.columns if cleaned[col].isna().any()
        },
        "default_rate": float(cleaned[TARGET_COL].mean()),
    }
    return cleaned, summary


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Impute missing numeric values using training-fold group medians with global fallback."""

    def __init__(self, group_rules: Optional[List[Tuple[str, str]]] = None) -> None:
        self.group_rules = group_rules or [
            ("loan_int_rate", "loan_grade"),
            ("person_emp_length", "person_home_ownership"),
        ]

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "GroupMedianImputer":
        df = pd.DataFrame(X).copy()
        self.group_medians_: Dict[Tuple[str, str], Dict[Any, float]] = {}
        self.global_medians_: Dict[str, float] = {}

        for target_col, group_col in self.group_rules:
            if target_col in df.columns:
                self.global_medians_[target_col] = float(df[target_col].median())
                if group_col in df.columns:
                    medians = df.groupby(group_col)[target_col].median().dropna().to_dict()
                    self.group_medians_[(target_col, group_col)] = {
                        k: float(v) for k, v in medians.items()
                    }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        for target_col, group_col in self.group_rules:
            if target_col not in df.columns:
                continue
            missing_mask = df[target_col].isna()
            if not missing_mask.any():
                continue

            group_map = self.group_medians_.get((target_col, group_col), {})
            if group_col in df.columns and group_map:
                mapped = df.loc[missing_mask, group_col].map(group_map)
                df.loc[missing_mask, target_col] = mapped

            still_missing = df[target_col].isna()
            if still_missing.any():
                df.loc[still_missing, target_col] = self.global_medians_[target_col]
        return df


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific credit risk features from raw loan application attributes."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "LoanFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()

        # Sanitize inference-time impossible values gracefully
        df["person_age"] = pd.to_numeric(df["person_age"], errors="coerce").clip(lower=18, upper=100)
        df["person_income"] = pd.to_numeric(df["person_income"], errors="coerce").clip(lower=1.0)
        df["loan_amnt"] = pd.to_numeric(df["loan_amnt"], errors="coerce").clip(lower=1.0)
        df["loan_int_rate"] = pd.to_numeric(df["loan_int_rate"], errors="coerce").clip(lower=0.0)
        df["person_emp_length"] = pd.to_numeric(df["person_emp_length"], errors="coerce").clip(
            lower=0.0, upper=60.0
        )
        df["cb_person_cred_hist_length"] = pd.to_numeric(
            df["cb_person_cred_hist_length"], errors="coerce"
        ).clip(lower=0.0)
        df["loan_percent_income"] = pd.to_numeric(
            df["loan_percent_income"], errors="coerce"
        ).clip(lower=0.0, upper=1.0)

        for col in ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]:
            df[col] = df[col].astype(str).str.strip().str.upper()

        df["log_person_income"] = np.log1p(df["person_income"])
        df["loan_to_income_calc"] = (df["loan_amnt"] / df["person_income"]).clip(upper=5.0)
        df["estimated_annual_interest"] = df["loan_amnt"] * (df["loan_int_rate"] / 100.0)
        df["interest_to_income_ratio"] = (
            df["estimated_annual_interest"] / df["person_income"]
        ).clip(upper=2.0)
        df["emp_to_age_ratio"] = (df["person_emp_length"] / df["person_age"]).clip(0.0, 1.0)
        df["cred_hist_to_age_ratio"] = (
            df["cb_person_cred_hist_length"] / df["person_age"]
        ).clip(0.0, 1.0)
        df["loan_grade_ordinal"] = df["loan_grade"].map(GRADE_ORDER).fillna(4).astype(float)
        df["cb_default_flag"] = (df["cb_person_default_on_file"] == "Y").astype(float)

        return df


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build leak-free preprocessing pipeline for numeric and categorical loan features."""
    numeric_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=numeric_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_MODEL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_MODEL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("group_imputer", GroupMedianImputer()),
            ("feature_engineer", LoanFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def prepare_train_test_data(
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
    """Load, clean, split (stratified), and optionally persist train/test splits."""
    raw_df = load_raw_dataset()
    cleaned_df, summary = clean_raw_dataset(raw_df)

    X = cleaned_df[RAW_FEATURE_COLUMNS].copy()
    y = cleaned_df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    summary["train_rows"] = int(len(X_train))
    summary["test_rows"] = int(len(X_test))
    summary["train_default_rate"] = float(y_train.mean())
    summary["test_default_rate"] = float(y_test.mean())

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_df = X_train.copy()
        train_df[TARGET_COL] = y_train
        test_df = X_test.copy()
        test_df[TARGET_COL] = y_test
        train_df.to_csv(TRAIN_DATA_PATH, index=False)
        test_df.to_csv(TEST_DATA_PATH, index=False)
        CLEANING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return X_train, X_test, y_train, y_test, summary


if __name__ == "__main__":
    _, _, _, _, report = prepare_train_test_data(save=True)
    print(json.dumps(report, indent=2))
