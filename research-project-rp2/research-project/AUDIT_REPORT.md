# Code correction and verification report

## Changes made

- Consolidated `main.py`, `generate_results.py`, the dashboard and SHAP workflow around `nids_core.py` as the canonical preprocessing/training implementation.
- Persisted the exact fitted preprocessing object and matching selected supervised model, Isolation Forest, attack-family encoder/models, and model metadata.
- Reworked SHAP to reuse the saved training-fitted category mappings and scaler, and to explain the selected tree classifier on the same 41-feature input view. The plot explicitly does not claim to explain the complete hybrid rule.
- Changed uploaded-traffic parsing to reject invalid/missing numeric values and empty categorical values instead of silently replacing invalid numbers with zero.
- Added validation for required preprocessing columns and PCA component bounds.
- Made model random seeds and parallel worker counts explicit.
- Added a deterministic, stratified, smaller-sample PCA ablation and feature-importance workflow so secondary experiments complete in practical time. These exploratory results are not the primary full-data benchmark.
- Added five automated checks in `test.py`.
- Updated the README, dashboard explanations and requirements ranges; removed obsolete standalone scaler/PCA artifacts and old plots from the earlier pipeline.

## Verification performed

- `python -m py_compile nids_core.py main.py generate_results.py shap_explainer.py dashboard/app.py test.py` — passed.
- `python test.py` — 5 tests passed.
- `python main.py` — completed successfully; trained models and saved current artifacts/metrics.
- `python generate_results.py` — completed successfully; regenerated comparison tables and plots.
- `python shap_explainer.py` — completed successfully; regenerated `results/shap_explanation.png`.

## Current primary benchmark (KDDTest+)

| Detector | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.8082 | 0.9211 | 0.7252 | 0.8115 | 0.8507 |
| SVM | 0.7557 | 0.9273 | 0.6193 | 0.7427 | 0.8902 |
| XGBoost | 0.8009 | 0.9678 | 0.6726 | 0.7936 | 0.9673 |
| LightGBM | 0.7970 | 0.9676 | 0.6656 | 0.7887 | 0.9663 |
| Isolation Forest | 0.7897 | 0.9737 | 0.6482 | 0.7783 | 0.9388 |
| Hybrid | 0.8490 | 0.9658 | 0.7617 | 0.8517 | 0.9413 |

The hybrid model has the highest F1 in this run, but XGBoost has higher AUC. The hybrid risk score is not a calibrated probability. Metrics are benchmark results on NSL-KDD's fixed test set, not evidence of production-network performance.

## Remaining verification limitation

The Streamlit package is not installed in the execution environment used for this audit. The dashboard passed Python syntax compilation, but its interactive browser runtime was not launched here. Install `requirements.txt` in a clean environment and run `streamlit run dashboard/app.py` to complete that environment-specific check.
