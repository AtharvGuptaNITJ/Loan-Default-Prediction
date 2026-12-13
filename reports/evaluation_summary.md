# Loan Default Prediction — Evaluation Report

## Winning Model: `HistGradientBoosting`

- **Test Set Size:** 6,483 held-out historical loans (default rate: 21.87%)
- **Recommended Decision Threshold (F1-Optimal OOF):** `0.4550`
- **Portfolio Cost-Optimal Threshold (OOF):** `0.1350`

### Test Metrics for `HistGradientBoosting` at Recommended Threshold (`0.4550`)

- **ROC-AUC:** `0.9398`
- **PR-AUC:** `0.8955`
- **Accuracy:** `0.9360`
- **Precision:** `0.9665`
- **Recall:** `0.7327`
- **F1-Score:** `0.8335`
- **Brier Score:** `0.0532`

## Model Comparison (5-Fold Stratified CV & Held-Out Test)

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy (@0.50) | Test Precision (@0.50) | Test Recall (@0.50) | Test F1 (@0.50) |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.9432 | 0.9398 | 0.8955 | 0.9368 | 0.9764 | 0.7285 | 0.8344 |
| GradientBoosting | 0.9424 | 0.9400 | 0.8960 | 0.9365 | 0.9745 | 0.7285 | 0.8337 |
| RandomForest | 0.9344 | 0.9308 | 0.8844 | 0.9280 | 0.9272 | 0.7278 | 0.8155 |
| LogisticRegression | 0.8827 | 0.8798 | 0.7300 | 0.7978 | 0.5245 | 0.8082 | 0.6361 |

## Portfolio Risk Management Impact (Held-Out Test Set)

Using threshold `0.4550` (declining applications above threshold):
- **Baseline Default Rate:** 21.87% (Expected Loss: $11,457,881.25)
- **Approved Portfolio Default Rate:** 7.01% (Approval Rate: 83.42%)
- **Defaults Prevented:** 1,039 (73.27% of all defaults caught)
- **Expected Credit Loss Avoided:** $8,868,825.00 (77.4% reduction)

### Risk Tier Breakdown

| Risk Tier | Action | Loans | Share | Observed Default Rate |
|---|---|---:|---:|---:|
| Low Risk | Auto-Approve | 4,981 | 76.83% | 5.4% |
| Moderate Risk | Standard Review / Approve with Conditions | 426 | 6.57% | 25.82% |
| High Risk | Manual Underwriting Review | 61 | 0.94% | 47.54% |
| Very High Risk | Decline / High Collateral Required | 1,015 | 15.66% | 99.51% |