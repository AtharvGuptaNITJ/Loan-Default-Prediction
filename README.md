# Loan Default Prediction — End-to-End Credit Risk Machine Learning System

An end-to-end machine learning project for predicting loan default risk to support credit underwriting, threshold-based decisioning, and loan portfolio risk management.

## 1. Historical Loan Dataset

- **Source:** Historical Credit Risk Dataset (`data/raw/credit_risk_dataset.csv`, 32,581 records; 32,411 after deduplication and outlier cleaning).
- **Feature Coverage:**
  - **Borrower Information:** `person_age`, `person_income`, `person_home_ownership`, `person_emp_length`
  - **Credit Score / Risk Tier Proxy:** `loan_grade` (`A`–`G` credit underwriting grade) and `loan_int_rate`
  - **Loan Terms & Amounts:** `loan_amnt`, `loan_intent`, `loan_percent_income`
  - **Repayment & Credit Bureau History:** `cb_person_default_on_file` (`Y`/`N`), `cb_person_cred_hist_length`
  - **Target (`loan_status`):** `0` = Non-Default (78.13%), `1` = Default (21.87%)

### Data Cleaning & Leak-Free Feature Engineering (`src/preprocessing.py`)
- Removed **165** exact duplicate records and **5** implausible age records (`person_age > 100`).
- Nullified **2** impossible employment lengths (`person_emp_length > person_age - 14`) for leak-free imputation.
- Built a scikit-learn `Pipeline` with:
  - `GroupMedianImputer`: imputes missing `loan_int_rate` using training-fold `loan_grade` medians and `person_emp_length` using `person_home_ownership` medians.
  - `LoanFeatureEngineer`: creates `log_person_income`, `loan_to_income_calc`, `estimated_annual_interest`, `interest_to_income_ratio`, `emp_to_age_ratio`, `cred_hist_to_age_ratio`, `loan_grade_ordinal`, and `cb_default_flag`.
  - `ColumnTransformer`: scales numeric features (for linear models) and one-hot encodes nominal categories.

## 2. Model Comparison & Evaluation Results

All four models were evaluated using **5-fold Stratified Cross-Validation** on the training split (`25,928` loans) and verified on the held-out test split (`6,483` loans):

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy (@0.50) | Test Precision (@0.50) | Test Recall (@0.50) | Test F1 (@0.50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Tuned)** | **0.9432** | **0.9398** | **0.8955** | **0.9368** | **0.9764** | **0.7285** | **0.8344** |
| GradientBoosting | 0.9424 | 0.9400 | 0.8960 | 0.9365 | 0.9745 | 0.7285 | 0.8337 |
| RandomForest | 0.9344 | 0.9308 | 0.8844 | 0.9280 | 0.9272 | 0.7278 | 0.8155 |
| LogisticRegression | 0.8827 | 0.8798 | 0.7300 | 0.7978 | 0.5245 | 0.8082 | 0.6361 |

- **Winning Model:** `HistGradientBoosting` (`Brier Score = 0.0532`, `Log Loss = 0.1929`).
- **Recommended F1-Optimal Threshold (OOF):** `0.4550` (`Accuracy = 0.9360`, `Precision = 0.9665`, `Recall = 0.7327`, `F1 = 0.8335`).

### Portfolio Risk Management Impact (Held-Out Test Set, `n = 6,483`)
Applying the recommended threshold (`0.4550`) with a 75% Loss Given Default (LGD) assumption:
- **Baseline Portfolio Default Rate:** `21.87%` (Expected Loss: `$11,457,881.25`)
- **Approved Portfolio Default Rate:** `7.01%` at `83.42%` approval rate
- **Defaults Prevented:** `1,039` (`73.27%` of defaults captured)
- **Expected Credit Loss Avoided:** `$8,868,825.00` (`77.40%` loss reduction)

| Risk Tier | Probability Band | Underwriting Action | Share | Observed Default Rate |
|---|---|---|---:|---:|
| Low Risk | `< 0.20` | Auto-Approve | 76.83% | 5.40% |
| Moderate Risk | `0.20 – 0.45` | Standard Review / Approve with Conditions | 6.57% | 25.82% |
| High Risk | `0.45 – 0.70` | Manual Underwriting Review | 0.94% | 47.54% |
| Very High Risk | `>= 0.70` | Decline / High Collateral Required | 15.66% | 99.51% |

## 3. Project Structure

```text
├── app.py                              # Zero-dependency web UI & JSON API (/health, /predict)
├── run_pipeline.py                     # One-command full pipeline (EDA -> Train -> Evaluate -> Predict)
├── requirements.txt                    # Python dependencies
├── data/
│   ├── raw/credit_risk_dataset.csv     # Raw historical loan dataset
│   └── processed/                      # Cleaned train.csv, test.csv, cleaning_summary.json
├── models/
│   ├── best_model.joblib               # Serialized winning sklearn pipeline
│   ├── candidate_models.joblib         # All 4 trained candidate pipelines
│   ├── model_metadata.json             # Optimal thresholds, risk tiers, and CV comparison
│   └── all_models_comparison.csv       # Tabular CV & test metrics across all models
├── notebooks/
│   └── 01_loan_default_end_to_end.ipynb # Executed notebook with embedded diagnostics & charts
├── reports/
│   ├── evaluation_summary.md           # Markdown evaluation & portfolio impact summary
│   ├── metrics_report.json             # Complete structured metrics & feature importance
│   ├── eda_summary.json                # EDA statistics
│   └── figures/                        # 9 high-resolution EDA, ROC/PR, CM, calibration, & risk charts
├── src/
│   ├── config.py                       # Paths, feature schemas, and risk policy constants
│   ├── data_collection.py              # Dataset loader, downloader, and schema validation
│   ├── preprocessing.py                # Cleaning, GroupMedianImputer, LoanFeatureEngineer
│   ├── eda.py                          # Exploratory data analysis visualizations
│   ├── train.py                        # Multi-model CV, tuning, and OOF threshold optimization
│   ├── evaluate.py                     # Evaluation plots, permutation importance, portfolio simulation
│   └── predict.py                      # LoanDefaultPredictor class and batch/single CLI
└── tests/
    └── test_pipeline.py                # Unit & integration tests (cleaning, pipeline, inference, API)
```

## 4. Quickstart

```bash
# 1. Install dependencies (if needed)
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (EDA -> Train -> Evaluate -> Sample Predict)
python run_pipeline.py

# 3. Score sample applicants or a custom CSV via CLI
python -m src.predict --sample
python -m src.predict --input data/processed/test.csv --output reports/scored_test.csv

# 4. Launch the interactive Loan Underwriting Web App
python app.py --host 127.0.0.1 --port 8000

# 5. Run automated tests
python -m unittest discover -s tests -v
```
