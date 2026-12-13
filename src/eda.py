"""Exploratory Data Analysis (EDA) script generating figures and summary statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, GRADE_ORDER, REPORTS_DIR, TARGET_COL
from src.data_collection import load_raw_dataset
from src.preprocessing import clean_raw_dataset

sns.set_theme(style="whitegrid", context="notebook")


def run_eda(output_dir: Path = FIGURES_DIR) -> Dict[str, Any]:
    """Generate EDA visualizations and summary statistics from cleaned historical loan data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    df, cleaning_summary = clean_raw_dataset(raw_df)

    # 1. Target class distribution & default rate by loan grade
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    counts = df[TARGET_COL].value_counts().sort_index()
    bars = axes[0].bar(
        ["Non-Default (0)", "Default (1)"],
        counts.values,
        color=["#2b6cb0", "#c53030"],
        width=0.55,
    )
    axes[0].set_title("Loan Default Status Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Loans")
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + len(df) * 0.01,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_ylim(0, counts.max() * 1.18)

    grade_stats = (
        df.groupby("loan_grade")[TARGET_COL]
        .agg(["mean", "count"])
        .reindex(sorted(GRADE_ORDER.keys(), key=GRADE_ORDER.get))
    )
    sns.barplot(
        x=grade_stats.index,
        y=grade_stats["mean"] * 100,
        ax=axes[1],
        palette="YlOrRd",
        hue=grade_stats.index,
        legend=False,
    )
    axes[1].set_title("Default Rate by Loan Grade (A = Best, G = Highest Risk)", fontweight="bold")
    axes[1].set_xlabel("Loan Grade")
    axes[1].set_ylabel("Default Rate (%)")
    for idx, (grade, row) in enumerate(grade_stats.iterrows()):
        axes[1].text(
            idx,
            row["mean"] * 100 + 1.5,
            f"{row['mean']*100:.1f}%\n(n={int(row['count']):,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_ylim(0, min(105, grade_stats["mean"].max() * 100 + 16))
    plt.tight_layout()
    fig.savefig(output_dir / "01_target_and_grade_default_rate.png", dpi=150)
    plt.close(fig)

    # 2. Default rate by loan intent, home ownership, and prior default history
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cat_specs = [
        ("loan_intent", "Default Rate by Loan Purpose"),
        ("person_home_ownership", "Default Rate by Home Ownership"),
        ("cb_person_default_on_file", "Default Rate by Historical Default on File"),
    ]
    for ax, (col, title) in zip(axes, cat_specs):
        grp = df.groupby(col)[TARGET_COL].mean().sort_values(ascending=False) * 100
        sns.barplot(x=grp.values, y=grp.index, ax=ax, palette="Blues_r", hue=grp.index, legend=False)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Default Rate (%)")
        ax.set_ylabel("")
        for i, val in enumerate(grp.values):
            ax.text(val + 0.7, i, f"{val:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, max(grp.values) * 1.22)
    plt.tight_layout()
    fig.savefig(output_dir / "02_categorical_default_rates.png", dpi=150)
    plt.close(fig)

    # 3. Numeric feature distributions by default status
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    num_plots = [
        ("loan_int_rate", "Interest Rate (%) by Default Status", None),
        ("loan_percent_income", "Loan-to-Income Ratio by Default Status", None),
        ("loan_amnt", "Loan Amount ($) by Default Status", None),
        ("person_income", "Annual Income ($) [Capped at 99th Pct]", df["person_income"].quantile(0.99)),
    ]
    for ax, (col, title, cap) in zip(axes.ravel(), num_plots):
        plot_df = df[[col, TARGET_COL]].dropna().copy()
        if cap is not None:
            plot_df = plot_df[plot_df[col] <= cap]
        plot_df["Status"] = plot_df[TARGET_COL].map({0: "Non-Default", 1: "Default"})
        sns.kdeplot(
            data=plot_df,
            x=col,
            hue="Status",
            fill=True,
            common_norm=False,
            alpha=0.35,
            palette={"Non-Default": "#2b6cb0", "Default": "#c53030"},
            ax=ax,
        )
        ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "03_numeric_distributions.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap of numerical attributes
    corr_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
        TARGET_COL,
    ]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numeric Loan Attributes", fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    eda_summary = {
        "cleaning_summary": cleaning_summary,
        "numeric_summary": df.describe().round(4).to_dict(),
        "default_rate_by_grade": {
            k: round(float(v), 4) for k, v in grade_stats["mean"].to_dict().items()
        },
        "default_rate_by_intent": {
            k: round(float(v), 4)
            for k, v in df.groupby("loan_intent")[TARGET_COL].mean().to_dict().items()
        },
        "default_rate_by_prior_default": {
            k: round(float(v), 4)
            for k, v in df.groupby("cb_person_default_on_file")[TARGET_COL].mean().to_dict().items()
        },
    }
    (REPORTS_DIR / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2), encoding="utf-8"
    )
    return eda_summary


if __name__ == "__main__":
    summary = run_eda()
    print("EDA complete. Default rate by grade:", summary["default_rate_by_grade"])
