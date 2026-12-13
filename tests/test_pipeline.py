"""Unit and integration tests for the Loan Default Prediction pipeline."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import HTTPServer
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from app import make_handler
from src.config import BEST_MODEL_PATH, RAW_FEATURE_COLUMNS, TARGET_COL
from src.data_collection import validate_schema
from src.evaluate import assign_risk_tier
from src.predict import SAMPLE_APPLICANTS, LoanDefaultPredictor
from src.preprocessing import (
    GroupMedianImputer,
    LoanFeatureEngineer,
    build_preprocessor,
    clean_raw_dataset,
)


def _sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "person_age": 32,
                "person_income": 75000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 6.0,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "loan_amnt": 10000,
                "loan_int_rate": 7.5,
                "loan_percent_income": 0.13,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 8,
                "loan_status": 0,
            },
            {
                "person_age": 24,
                "person_income": 30000,
                "person_home_ownership": "RENT",
                "person_emp_length": 1.0,
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "E",
                "loan_amnt": 12000,
                "loan_int_rate": np.nan,
                "loan_percent_income": 0.40,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 2,
                "loan_status": 1,
            },
            # Duplicate of row 0
            {
                "person_age": 32,
                "person_income": 75000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 6.0,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "loan_amnt": 10000,
                "loan_int_rate": 7.5,
                "loan_percent_income": 0.13,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 8,
                "loan_status": 0,
            },
            # Implausible age
            {
                "person_age": 144,
                "person_income": 50000,
                "person_home_ownership": "OWN",
                "person_emp_length": 5.0,
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "loan_amnt": 5000,
                "loan_int_rate": 10.5,
                "loan_percent_income": 0.10,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 4,
                "loan_status": 0,
            },
            # Implausible employment length (123 yrs for 22-year-old)
            {
                "person_age": 22,
                "person_income": 40000,
                "person_home_ownership": "RENT",
                "person_emp_length": 123.0,
                "loan_intent": "EDUCATION",
                "loan_grade": "C",
                "loan_amnt": 8000,
                "loan_int_rate": 13.0,
                "loan_percent_income": 0.20,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 3,
                "loan_status": 1,
            },
        ]
    )


class TestDataAndPreprocessing(unittest.TestCase):
    def test_validate_schema_raises_on_missing_columns(self) -> None:
        bad_df = pd.DataFrame({"person_age": [25]})
        with self.assertRaises(ValueError):
            validate_schema(bad_df, require_target=True)

    def test_clean_raw_dataset_removes_duplicates_and_outliers(self) -> None:
        df = _sample_dataframe()
        cleaned, summary = clean_raw_dataset(df)
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertEqual(summary["invalid_age_rows_removed"], 1)
        self.assertEqual(summary["invalid_emp_length_nullified"], 1)
        self.assertEqual(len(cleaned), 3)
        self.assertTrue(cleaned["person_emp_length"].isna().sum() == 1)

    def test_group_median_imputer_and_fallback(self) -> None:
        train_df = pd.DataFrame(
            {
                "loan_grade": ["A", "A", "B", "B"],
                "loan_int_rate": [7.0, 8.0, 11.0, 13.0],
                "person_home_ownership": ["RENT", "RENT", "OWN", "OWN"],
                "person_emp_length": [2.0, 4.0, 6.0, 8.0],
            }
        )
        test_df = pd.DataFrame(
            {
                "loan_grade": ["A", "Z"],  # Z unseen -> global median fallback
                "loan_int_rate": [np.nan, np.nan],
                "person_home_ownership": ["OWN", "OTHER"],
                "person_emp_length": [np.nan, np.nan],
            }
        )
        imputer = GroupMedianImputer().fit(train_df)
        transformed = imputer.transform(test_df)
        self.assertAlmostEqual(transformed.loc[0, "loan_int_rate"], 7.5)
        self.assertAlmostEqual(transformed.loc[1, "loan_int_rate"], 9.5)
        self.assertAlmostEqual(transformed.loc[0, "person_emp_length"], 7.0)
        self.assertAlmostEqual(transformed.loc[1, "person_emp_length"], 5.0)

    def test_preprocessor_outputs_clean_matrix(self) -> None:
        df, _ = clean_raw_dataset(_sample_dataframe())
        X = df[RAW_FEATURE_COLUMNS]
        y = df[TARGET_COL]
        pre = build_preprocessor(scale_numeric=True)
        X_mat = pre.fit_transform(X, y)
        self.assertEqual(X_mat.shape[0], len(X))
        self.assertFalse(np.isnan(X_mat).any())

    def test_feature_engineer_creates_domain_features(self) -> None:
        df, _ = clean_raw_dataset(_sample_dataframe())
        fe = LoanFeatureEngineer()
        out = fe.transform(df[RAW_FEATURE_COLUMNS])
        for col in [
            "log_person_income",
            "loan_to_income_calc",
            "estimated_annual_interest",
            "interest_to_income_ratio",
            "loan_grade_ordinal",
            "cb_default_flag",
        ]:
            self.assertIn(col, out.columns)


class TestTrainedModelInference(unittest.TestCase):
    @unittest.skipUnless(BEST_MODEL_PATH.exists(), "Trained model artifact not present yet.")
    def test_predictor_single_and_batch(self) -> None:
        predictor = LoanDefaultPredictor()
        low_risk = predictor.predict_one(SAMPLE_APPLICANTS[0])
        high_risk = predictor.predict_one(SAMPLE_APPLICANTS[1])

        for res in (low_risk, high_risk):
            self.assertGreaterEqual(res["default_probability"], 0.0)
            self.assertLessEqual(res["default_probability"], 1.0)
            self.assertIn(res["predicted_default"], (0, 1))
            self.assertTrue(len(res["risk_tier"]) > 0)

        # High-risk applicant should have substantially higher default probability
        self.assertGreater(high_risk["default_probability"], low_risk["default_probability"])

        batch = predictor.predict_batch(SAMPLE_APPLICANTS)
        self.assertEqual(len(batch), 2)
        self.assertIn("default_probability", batch.columns)
        self.assertIn("recommended_decision", batch.columns)

    def test_assign_risk_tier_boundaries(self) -> None:
        self.assertEqual(assign_risk_tier(0.05), "Low Risk")
        self.assertEqual(assign_risk_tier(0.30), "Moderate Risk")
        self.assertEqual(assign_risk_tier(0.55), "High Risk")
        self.assertEqual(assign_risk_tier(0.85), "Very High Risk")

    @unittest.skipUnless(BEST_MODEL_PATH.exists(), "Trained model artifact not present yet.")
    def test_web_app_health_and_predict_endpoints(self) -> None:
        predictor = LoanDefaultPredictor()
        server = HTTPServer(("127.0.0.1", 0), make_handler(predictor))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/predict",
                data=json.dumps(SAMPLE_APPLICANTS[0]).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["risk_tier"], "Low Risk")
                self.assertIn("default_probability", body)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
