"""Model training, cross-validation, hyperparameter tuning, and threshold optimization."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    FALSE_POSITIVE_OPPORTUNITY_COST_RATIO,
    LOSS_GIVEN_DEFAULT,
    MODEL_METADATA_PATH,
    MODELS_COMPARISON_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    RISK_TIERS,
)
from src.preprocessing import build_preprocessor, prepare_train_test_data

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute comprehensive binary classification and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }


def optimize_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    loan_amounts: np.ndarray,
) -> Dict[str, Any]:
    """Find F1-optimal and portfolio-loss-optimal thresholds on OOF probabilities."""
    thresholds = np.linspace(0.10, 0.85, 151)
    best_f1_thresh = 0.50
    best_f1 = -1.0

    best_cost_thresh = 0.50
    min_total_cost = float("inf")

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_f1_thresh = float(t)

        # Portfolio expected cost:
        # FN (approved defaulter): LGD * loan_amount
        # FP (declined non-defaulter): opportunity cost * loan_amount
        fn_mask = (y_true == 1) & (y_pred == 0)
        fp_mask = (y_true == 0) & (y_pred == 1)
        total_cost = float(
            np.sum(loan_amounts[fn_mask]) * LOSS_GIVEN_DEFAULT
            + np.sum(loan_amounts[fp_mask]) * FALSE_POSITIVE_OPPORTUNITY_COST_RATIO
        )
        if total_cost < min_total_cost:
            min_total_cost = total_cost
            best_cost_thresh = float(t)

    return {
        "default_threshold": 0.50,
        "f1_optimal_threshold": round(best_f1_thresh, 4),
        "f1_optimal_oof_f1": round(float(best_f1), 4),
        "portfolio_optimal_threshold": round(best_cost_thresh, 4),
        "portfolio_min_oof_cost": round(min_total_cost, 2),
    }


def build_candidate_pipelines() -> Dict[str, Pipeline]:
    """Create candidate classification pipelines covering linear, bagging, and GBM families."""
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1500,
                        C=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=16,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=250,
                        learning_rate=0.06,
                        max_depth=4,
                        subsample=0.85,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=350,
                        learning_rate=0.05,
                        max_leaf_nodes=45,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def tune_hist_gbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Run lightweight RandomizedSearchCV to tune HistGradientBoosting hyperparameters."""
    base_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            ),
        ]
    )
    param_distributions = {
        "classifier__max_iter": [250, 350, 450],
        "classifier__learning_rate": [0.03, 0.05, 0.08],
        "classifier__max_leaf_nodes": [31, 45, 63],
        "classifier__min_samples_leaf": [15, 25, 40],
        "classifier__l2_regularization": [0.1, 1.0, 5.0],
    }
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_distributions,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best_params


def train_and_select_models() -> Dict[str, Any]:
    """Train all candidate models with stratified CV, tune top GBM, and save best artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, cleaning_summary = prepare_train_test_data(save=True)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_pipelines()

    comparison_rows = []
    oof_probs_by_model: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        logger.info("Evaluating %s with %d-fold Stratified CV...", name, CV_FOLDS)
        if name == "HistGradientBoosting":
            tuned_pipe, best_params = tune_hist_gbm(X_train, y_train, cv)
            pipe = tuned_pipe
            logger.info("Tuned HistGradientBoosting params: %s", best_params)
        else:
            best_params = {}

        oof_prob = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_probs_by_model[name] = oof_prob
        cv_metrics = compute_classification_metrics(y_train.to_numpy(), oof_prob, threshold=0.50)

        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        test_prob = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_classification_metrics(y_test.to_numpy(), test_prob, threshold=0.50)

        row = {
            "model": name,
            **{f"cv_{k}": round(v, 5) for k, v in cv_metrics.items()},
            **{f"test_{k}": round(v, 5) for k, v in test_metrics.items()},
            "tuned_params": json.dumps(best_params) if best_params else "default",
        }
        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_roc_auc", ascending=False)
    comparison_df.to_csv(MODELS_COMPARISON_PATH, index=False)

    best_model_name = str(comparison_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    best_oof_prob = oof_probs_by_model[best_model_name]

    threshold_info = optimize_thresholds(
        y_true=y_train.to_numpy(),
        y_prob=best_oof_prob,
        loan_amounts=X_train["loan_amnt"].to_numpy(),
    )

    joblib.dump(best_model, BEST_MODEL_PATH, compress=3)
    joblib.dump(fitted_models, MODELS_DIR / "candidate_models.joblib", compress=3)

    metadata = {
        "best_model_name": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "feature_columns": RAW_FEATURE_COLUMNS,
        "thresholds": threshold_info,
        "recommended_threshold": threshold_info["f1_optimal_threshold"],
        "risk_tiers": [
            {"label": label, "min_prob": lo, "max_prob": hi, "action": action}
            for label, lo, hi, action in RISK_TIERS
        ],
        "cleaning_summary": cleaning_summary,
        "model_comparison": comparison_df.to_dict(orient="records"),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Best model: %s | CV ROC-AUC: %.4f | F1-opt threshold: %.4f",
        best_model_name,
        float(comparison_df.iloc[0]["cv_roc_auc"]),
        threshold_info["f1_optimal_threshold"],
    )
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    meta = train_and_select_models()
    print(pd.DataFrame(meta["model_comparison"]).to_string(index=False))
