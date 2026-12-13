"""Inference module and CLI for predicting loan default risk on new applicants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, MODEL_METADATA_PATH, RAW_FEATURE_COLUMNS, RISK_TIERS
from src.data_collection import validate_schema


class LoanDefaultPredictor:
    """End-to-end predictor wrapping trained pipeline, optimal threshold, and risk tiering."""

    def __init__(
        self,
        model_path: Path = BEST_MODEL_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run 'python -m src.train' first."
            )
        self.pipeline = joblib.load(self.model_path)
        self.metadata: Dict[str, Any] = (
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if self.metadata_path.exists()
            else {}
        )
        self.threshold = float(self.metadata.get("recommended_threshold", 0.50))
        self.model_name = str(self.metadata.get("best_model_name", "BestModel"))

    @staticmethod
    def _classify_tier(prob: float) -> Dict[str, str]:
        for label, lo, hi, action in RISK_TIERS:
            if lo <= prob < hi:
                return {"risk_tier": label, "recommended_decision": action}
        return {"risk_tier": RISK_TIERS[-1][0], "recommended_decision": RISK_TIERS[-1][3]}

    @staticmethod
    def _summarize_risk_drivers(record: Dict[str, Any]) -> List[str]:
        """Identify key interpretable underwriting risk/strength factors for an applicant."""
        drivers: List[str] = []
        dti = float(record.get("loan_percent_income") or 0.0)
        if dti >= 0.35:
            drivers.append(f"High debt-to-income ratio ({dti:.0%} of annual income)")
        elif dti <= 0.15:
            drivers.append(f"Conservative loan-to-income ratio ({dti:.0%})")

        grade = str(record.get("loan_grade", "")).upper()
        if grade in {"D", "E", "F", "G"}:
            drivers.append(f"Sub-prime credit grade ({grade})")
        elif grade in {"A", "B"}:
            drivers.append(f"Strong credit grade ({grade})")

        if str(record.get("cb_person_default_on_file", "")).upper() == "Y":
            drivers.append("Historical credit bureau default on file")

        rate = record.get("loan_int_rate")
        if rate is not None and pd.notna(rate) and float(rate) >= 14.0:
            drivers.append(f"Elevated interest rate ({float(rate):.2f}%)")

        ownership = str(record.get("person_home_ownership", "")).upper()
        if ownership == "RENT":
            drivers.append("Renter housing status (higher historical default incidence)")
        elif ownership in {"MORTGAGE", "OWN"}:
            drivers.append(f"Homeownership stability ({ownership})")

        return drivers[:4]

    def predict_batch(
        self,
        data: Union[pd.DataFrame, List[Dict[str, Any]]],
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score a DataFrame or list of applicant dictionaries."""
        df = pd.DataFrame(data).copy()
        validate_schema(df, require_target=False)

        thresh = self.threshold if threshold is None else float(threshold)
        probs = self.pipeline.predict_proba(df[RAW_FEATURE_COLUMNS])[:, 1]
        preds = (probs >= thresh).astype(int)

        out = df.copy()
        out["default_probability"] = probs.round(4)
        out["predicted_default"] = preds
        tiers = [self._classify_tier(float(p)) for p in probs]
        out["risk_tier"] = [t["risk_tier"] for t in tiers]
        out["recommended_decision"] = [t["recommended_decision"] for t in tiers]
        return out

    def predict_one(
        self,
        applicant: Dict[str, Any],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Score a single loan applicant and return prediction with risk drivers."""
        scored = self.predict_batch([applicant], threshold=threshold).iloc[0]
        thresh = self.threshold if threshold is None else float(threshold)
        return {
            "model": self.model_name,
            "threshold_used": round(thresh, 4),
            "default_probability": float(scored["default_probability"]),
            "predicted_default": int(scored["predicted_default"]),
            "risk_tier": str(scored["risk_tier"]),
            "recommended_decision": str(scored["recommended_decision"]),
            "key_factors": self._summarize_risk_drivers(applicant),
        }


SAMPLE_APPLICANTS = [
    {
        "person_age": 34,
        "person_income": 92000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 8.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "loan_amnt": 10000,
        "loan_int_rate": 7.49,
        "loan_percent_income": 0.11,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 10,
    },
    {
        "person_age": 23,
        "person_income": 28000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "E",
        "loan_amnt": 14000,
        "loan_int_rate": 17.25,
        "loan_percent_income": 0.50,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score loan applicants for default risk.")
    parser.add_argument("--input", type=Path, help="Path to input CSV of applicants.")
    parser.add_argument("--output", type=Path, help="Optional path to save scored CSV.")
    parser.add_argument("--threshold", type=float, default=None, help="Override probability cutoff.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run inference on built-in low-risk and high-risk sample applicants.",
    )
    args = parser.parse_args()

    predictor = LoanDefaultPredictor()
    if args.input:
        df_in = pd.read_csv(args.input)
        scored = predictor.predict_batch(df_in, threshold=args.threshold)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            scored.to_csv(args.output, index=False)
            print(f"Saved {len(scored)} scored applications to {args.output}")
        else:
            print(scored.head(10).to_string(index=False))
    else:
        results = [predictor.predict_one(app, threshold=args.threshold) for app in SAMPLE_APPLICANTS]
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
