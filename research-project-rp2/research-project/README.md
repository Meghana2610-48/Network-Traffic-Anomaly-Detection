# Hybrid ML Framework for Network Anomaly Detection & Cyber Threat Analysis

A research prototype that evaluates supervised network-traffic classifiers, an Isolation Forest anomaly detector, a hybrid decision rule, and multi-class attack-family classification using NSL-KDD. A Streamlit dashboard supports exploration and batch scoring.

## Requirements

- Python 3.10–3.13 recommended.
- Install dependencies: `python -m pip install -r requirements.txt`

## Run

Run commands from the project root (`research-project/`):

```bash
python test.py
python main.py
streamlit run dashboard/app.py
```

Optional: regenerate research figures and CSV summaries with `python generate_results.py`. Generate a SHAP explanation after training with `python shap_explainer.py`.

## Methodology

1. **Preprocessing:** the categorical mappings, StandardScaler and PCA are fitted on KDDTrain+ only. Unknown categories in later data are mapped to `-1`.
2. **Binary supervised detection:** Naive Bayes and Linear SVM use 20 PCA components; XGBoost and LightGBM use all 41 scaled features. The model-to-view mapping is centralized in `nids_core.py`.
3. **Anomaly detection:** Isolation Forest is fitted only on normal training records. Its anomaly reference distribution is derived from those normal training records; the 95th-percentile cutoff is fixed in advance.
4. **Hybrid rule:** the selected tree classifier and anomaly layer are combined using a maximum risk score. A score of at least 0.5 flags an attack. This is a **decision/risk score, not a calibrated probability**.
5. **Attack-family classification:** a separate LightGBM classifier predicts Normal, DoS, Probe, R2L or U2R.

## Reproducibility and artifacts

`main.py` and `generate_results.py` both use the same canonical pipeline in `nids_core.py`. Training saves the fitted preprocessing object (`models/prep.pkl`), selected supervised model (`models/best_model.pkl`), anomaly detector, attack-family models and metadata. Do not mix these files with older standalone scaler/PCA artifacts.

`shap_explainer.py` loads the same persisted preprocessing and classifier. Its plot explains the supervised tree classifier only; it does not explain the complete hybrid rule or Isolation Forest.

The PCA ablation uses a reduced estimator count for its XGBoost/LightGBM runs to keep the exploratory comparison practical. The primary detector benchmark uses the main model configuration.

## Dashboard notes and limitations

- The Live Monitor tab replays sampled NSL-KDD records; it does not capture live packets from a network interface.
- Uploaded traffic must contain 41 feature columns, optionally followed by label and difficulty. Invalid numeric values are rejected rather than silently replaced with zero.
- NSL-KDD is an older benchmark and does not establish performance on contemporary production traffic. External validation on newer datasets (for example UNSW-NB15 or CIC-IDS2017) is future work.
- Reported metrics are measured on KDDTest+. They should be interpreted in light of dataset shift, unseen attack variants, class imbalance and the absence of a separate validation set.
