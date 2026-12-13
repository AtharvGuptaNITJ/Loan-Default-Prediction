"""Single-command end-to-end orchestrator: EDA -> Training -> Evaluation -> Sample Scoring."""

from __future__ import annotations

import json
import logging

from src.eda import run_eda
from src.evaluate import evaluate_all_models
from src.predict import SAMPLE_APPLICANTS, LoanDefaultPredictor
from src.train import train_and_select_models


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    logging.info("Step 1/4: Running Exploratory Data Analysis...")
    run_eda()

    logging.info("Step 2/4: Training and tuning classification models...")
    train_and_select_models()

    logging.info("Step 3/4: Evaluating models and simulating portfolio impact...")
    report = evaluate_all_models()

    logging.info("Step 4/4: Running sample inference...")
    predictor = LoanDefaultPredictor()
    samples = [predictor.predict_one(app) for app in SAMPLE_APPLICANTS]

    print("\n=== Best Model Summary ===")
    print("Best model:", report["best_model_name"])
    print("Recommended threshold:", report["recommended_threshold"])
    print("Sample predictions:")
    print(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
