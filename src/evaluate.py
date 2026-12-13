"""Model evaluation, interpretability, calibration, and portfolio risk impact analysis."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    BEST_MODEL_PATH,
    EVALUATION_SUMMARY_PATH,
    FALSE_POSITIVE_OPPORTUNITY_COST_RATIO,
    FIGURES_DIR,
    LOSS_GIVEN_DEFAULT,
    METRICS_REPORT_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    REPORTS_DIR,
    RISK_TIERS,
    TARGET_COL,
    TEST_DATA_PATH,
)
from src.train import compute_classification_metrics

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def assign_risk_tier(prob: float) -> str:
    """Assign human-readable credit risk tier based on predicted probability of default."""
    for label, lo, hi, _ in RISK_TIERS:
        if lo <= prob < hi:
            return label
    return RISK_TIERS[-1][0]


def simulate_portfolio_impact(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Simulate lending portfolio default reduction and exposure management on test data."""
    y_true = test_df[TARGET_COL].to_numpy()
    loan_amnt = test_df["loan_amnt"].to_numpy()

    total_loans = int(len(y_true))
    total_principal = float(np.sum(loan_amnt))
    baseline_defaults = int(np.sum(y_true))
    baseline_default_principal = float(np.sum(loan_amnt[y_true == 1]))
    baseline_expected_loss = baseline_default_principal * LOSS_GIVEN_DEFAULT

    approved_mask = y_prob < threshold
    declined_mask = ~approved_mask

    approved_loans = int(np.sum(approved_mask))
    approved_principal = float(np.sum(loan_amnt[approved_mask]))
    approved_defaults = int(np.sum(y_true[approved_mask]))
    approved_default_principal = float(np.sum(loan_amnt[approved_mask & (y_true == 1)]))
    model_expected_loss = approved_default_principal * LOSS_GIVEN_DEFAULT

    prevented_defaults = baseline_defaults - approved_defaults
    prevented_loss = baseline_expected_loss - model_expected_loss

    tier_series = pd.Series([assign_risk_tier(p) for p in y_prob], index=test_df.index)
    tier_rows: List[Dict[str, Any]] = []
    for label, _, _, action in RISK_TIERS:
        mask = tier_series == label
        count = int(mask.sum())
        tier_rows.append(
            {
                "risk_tier": label,
                "recommended_action": action,
                "loan_count": count,
                "share_pct": round(count / total_loans * 100, 2),
                "actual_default_rate_pct": round(float(y_true[mask].mean() * 100) if count else 0.0, 2),
                "total_principal": round(float(loan_amnt[mask].sum()), 2),
            }
        )

    return {
        "threshold_used": round(float(threshold), 4),
        "total_test_loans": total_loans,
        "total_requested_principal": round(total_principal, 2),
        "baseline_default_rate_pct": round(baseline_defaults / total_loans * 100, 2),
        "baseline_expected_loss": round(baseline_expected_loss, 2),
        "approved_loans": approved_loans,
        "approval_rate_pct": round(approved_loans / total_loans * 100, 2),
        "declined_loans": int(np.sum(declined_mask)),
        "approved_portfolio_default_rate_pct": round(
            approved_defaults / max(approved_loans, 1) * 100, 2
        ),
        "approved_portfolio_expected_loss": round(model_expected_loss, 2),
        "defaults_prevented": int(prevented_defaults),
        "default_capture_recall_pct": round(prevented_defaults / max(baseline_defaults, 1) * 100, 2),
        "expected_loss_avoided": round(prevented_loss, 2),
        "expected_loss_reduction_pct": round(
            prevented_loss / max(baseline_expected_loss, 1.0) * 100, 2
        ),
        "risk_tier_breakdown": tier_rows,
    }


def evaluate_all_models() -> Dict[str, Any]:
    """Generate comprehensive evaluation charts, metrics JSON, and markdown summary."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(TEST_DATA_PATH)
    X_test = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COL].to_numpy()

    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    best_model_name = metadata["best_model_name"]
    opt_threshold = float(metadata["recommended_threshold"])
    portfolio_threshold = float(metadata["thresholds"]["portfolio_optimal_threshold"])

    candidates_path = MODELS_DIR / "candidate_models.joblib"
    if candidates_path.exists():
        fitted_models: Dict[str, Any] = joblib.load(candidates_path)
    else:
        fitted_models = {best_model_name: joblib.load(BEST_MODEL_PATH)}

    best_model = fitted_models[best_model_name]
    probs_by_model = {name: model.predict_proba(X_test)[:, 1] for name, model in fitted_models.items()}
    best_prob = probs_by_model[best_model_name]

    # 1. ROC & PR Curves across all models
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name, prob in probs_by_model.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, prob, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    axes[0].set_title("ROC Curves Comparison (Held-Out Test Set)", fontweight="bold")
    axes[0].legend(loc="lower right")
    axes[1].set_title("Precision-Recall Curves (Held-Out Test Set)", fontweight="bold")
    axes[1].legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_roc_and_pr_curves.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrices (0.50 default vs optimal threshold)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, thresh, label in [
        (axes[0], 0.50, "Default Threshold (0.50)"),
        (axes[1], opt_threshold, f"F1-Optimal Threshold ({opt_threshold:.2f})"),
    ]:
        cm = confusion_matrix(y_test, (best_prob >= thresh).astype(int))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["Non-Default (0)", "Default (1)"]
        )
        disp.plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)
        ax.set_title(f"{best_model_name}\n{label}", fontweight="bold")
        ax.grid(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 3. Calibration Curve + Threshold Sensitivity Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for name, prob in probs_by_model.items():
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="uniform")
        axes[0].plot(mean_pred, frac_pos, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    axes[0].set_title("Probability Calibration Curve (Reliability)", fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Default Probability")
    axes[0].set_ylabel("Observed Default Fraction")
    axes[0].legend(loc="upper left")

    thresholds = np.linspace(0.10, 0.85, 76)
    precisions, recalls, f1s, costs = [], [], [], []
    loan_amnt = test_df["loan_amnt"].to_numpy()
    for t in thresholds:
        pred = (best_prob >= t).astype(int)
        precisions.append(precision_score(y_test, pred, zero_division=0))
        recalls.append(recall_score(y_test, pred, zero_division=0))
        f1s.append(f1_score(y_test, pred, zero_division=0))
        fn_cost = np.sum(loan_amnt[(y_test == 1) & (pred == 0)]) * LOSS_GIVEN_DEFAULT
        fp_cost = np.sum(loan_amnt[(y_test == 0) & (pred == 1)]) * FALSE_POSITIVE_OPPORTUNITY_COST_RATIO
        costs.append((fn_cost + fp_cost) / 1e6)

    axes[1].plot(thresholds, precisions, label="Precision", linewidth=2)
    axes[1].plot(thresholds, recalls, label="Recall", linewidth=2)
    axes[1].plot(thresholds, f1s, label="F1-Score", linewidth=2)
    axes[1].axvline(opt_threshold, color="red", linestyle="--", label=f"F1 Opt ({opt_threshold:.2f})")
    axes[1].axvline(
        portfolio_threshold,
        color="purple",
        linestyle=":",
        label=f"Portfolio Cost Opt ({portfolio_threshold:.2f})",
    )
    ax2 = axes[1].twinx()
    ax2.plot(thresholds, costs, color="gray", alpha=0.55, linestyle="-.", label="Expected Cost ($M)")
    ax2.set_ylabel("Expected Portfolio Cost ($ Millions)", color="gray")
    axes[1].set_title(f"{best_model_name}: Threshold Trade-offs", fontweight="bold")
    axes[1].set_xlabel("Decision Probability Threshold")
    axes[1].set_ylabel("Classification Score")
    axes[1].legend(loc="center right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "07_calibration_and_threshold_analysis.png", dpi=150)
    plt.close(fig)

    # 4. Permutation Importance on raw input features (interpretable for stakeholders)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": RAW_FEATURE_COLUMNS,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        imp_df["feature"],
        imp_df["importance_mean"],
        xerr=imp_df["importance_std"],
        color="#2b6cb0",
        alpha=0.88,
    )
    ax.set_title(
        f"{best_model_name}: Permutation Feature Importance (Test ROC-AUC Drop)",
        fontweight="bold",
    )
    ax.set_xlabel("Mean Decrease in ROC-AUC When Shuffled")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "08_feature_importance.png", dpi=150)
    plt.close(fig)

    # 5. Portfolio Risk Tier Segmentation
    portfolio_f1 = simulate_portfolio_impact(test_df, best_prob, opt_threshold)
    portfolio_cost = simulate_portfolio_impact(test_df, best_prob, portfolio_threshold)
    tier_df = pd.DataFrame(portfolio_f1["risk_tier_breakdown"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#2f855a", "#d69e2e", "#dd6b20", "#c53030"]
    axes[0].bar(tier_df["risk_tier"], tier_df["loan_count"], color=colors)
    axes[0].set_title("Test Portfolio Volume by Predicted Risk Tier", fontweight="bold")
    axes[0].set_ylabel("Number of Applications")
    axes[0].tick_params(axis="x", rotation=15)
    for i, row in tier_df.iterrows():
        axes[0].text(
            i,
            row["loan_count"] + len(test_df) * 0.01,
            f"{row['loan_count']:,}\n({row['share_pct']}%)",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, tier_df["loan_count"].max() * 1.18)

    axes[1].bar(tier_df["risk_tier"], tier_df["actual_default_rate_pct"], color=colors)
    axes[1].set_title("Observed Default Rate by Predicted Risk Tier", fontweight="bold")
    axes[1].set_ylabel("Observed Default Rate (%)")
    axes[1].tick_params(axis="x", rotation=15)
    for i, row in tier_df.iterrows():
        axes[1].text(
            i,
            row["actual_default_rate_pct"] + 1.8,
            f"{row['actual_default_rate_pct']:.1f}%",
            ha="center",
            fontsize=9.5,
        )
    axes[1].set_ylim(0, 108)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "09_portfolio_risk_tiers.png", dpi=150)
    plt.close(fig)

    test_metrics_all = {
        name: {
            "at_0.50": compute_classification_metrics(y_test, prob, threshold=0.50),
            "at_recommended_threshold": compute_classification_metrics(
                y_test, prob, threshold=opt_threshold
            )
            if name == best_model_name
            else None,
        }
        for name, prob in probs_by_model.items()
    }

    report = {
        "best_model_name": best_model_name,
        "recommended_threshold": opt_threshold,
        "portfolio_optimal_threshold": portfolio_threshold,
        "test_set_size": int(len(test_df)),
        "test_metrics_by_model": test_metrics_all,
        "top_features_permutation_importance": imp_df.sort_values(
            "importance_mean", ascending=False
        )
        .round(5)
        .to_dict(orient="records"),
        "portfolio_simulation_f1_threshold": portfolio_f1,
        "portfolio_simulation_cost_threshold": portfolio_cost,
    }
    METRICS_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write clean human-readable evaluation summary markdown
    comp_rows = metadata["model_comparison"]
    comp_lines = [
        "| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy (@0.50) | Test Precision (@0.50) | Test Recall (@0.50) | Test F1 (@0.50) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comp_rows:
        comp_lines.append(
            f"| {r['model']} | {r['cv_roc_auc']:.4f} | {r['test_roc_auc']:.4f} | "
            f"{r['test_pr_auc']:.4f} | {r['test_accuracy']:.4f} | {r['test_precision']:.4f} | "
            f"{r['test_recall']:.4f} | {r['test_f1']:.4f} |"
        )

    best_opt = test_metrics_all[best_model_name]["at_recommended_threshold"]
    summary_md = f"""# Loan Default Prediction — Evaluation Report

## Winning Model: `{best_model_name}`

- **Test Set Size:** {len(test_df):,} held-out historical loans (default rate: {y_test.mean()*100:.2f}%)
- **Recommended Decision Threshold (F1-Optimal OOF):** `{opt_threshold:.4f}`
- **Portfolio Cost-Optimal Threshold (OOF):** `{portfolio_threshold:.4f}`

### Test Metrics for `{best_model_name}` at Recommended Threshold (`{opt_threshold:.4f}`)

- **ROC-AUC:** `{best_opt['roc_auc']:.4f}`
- **PR-AUC:** `{best_opt['pr_auc']:.4f}`
- **Accuracy:** `{best_opt['accuracy']:.4f}`
- **Precision:** `{best_opt['precision']:.4f}`
- **Recall:** `{best_opt['recall']:.4f}`
- **F1-Score:** `{best_opt['f1']:.4f}`
- **Brier Score:** `{best_opt['brier_score']:.4f}`

## Model Comparison (5-Fold Stratified CV & Held-Out Test)

{chr(10).join(comp_lines)}

## Portfolio Risk Management Impact (Held-Out Test Set)

Using threshold `{opt_threshold:.4f}` (declining applications above threshold):
- **Baseline Default Rate:** {portfolio_f1['baseline_default_rate_pct']}% (Expected Loss: ${portfolio_f1['baseline_expected_loss']:,.2f})
- **Approved Portfolio Default Rate:** {portfolio_f1['approved_portfolio_default_rate_pct']}% (Approval Rate: {portfolio_f1['approval_rate_pct']}%)
- **Defaults Prevented:** {portfolio_f1['defaults_prevented']:,} ({portfolio_f1['default_capture_recall_pct']}% of all defaults caught)
- **Expected Credit Loss Avoided:** ${portfolio_f1['expected_loss_avoided']:,.2f} ({portfolio_f1['expected_loss_reduction_pct']}% reduction)

### Risk Tier Breakdown

| Risk Tier | Action | Loans | Share | Observed Default Rate |
|---|---|---:|---:|---:|
""" + "\n".join(
        f"| {t['risk_tier']} | {t['recommended_action']} | {t['loan_count']:,} | {t['share_pct']}% | {t['actual_default_rate_pct']}% |"
        for t in portfolio_f1["risk_tier_breakdown"]
    )
    EVALUATION_SUMMARY_PATH.write_text(summary_md, encoding="utf-8")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    rep = evaluate_all_models()
    print(EVALUATION_SUMMARY_PATH.read_text(encoding="utf-8"))
