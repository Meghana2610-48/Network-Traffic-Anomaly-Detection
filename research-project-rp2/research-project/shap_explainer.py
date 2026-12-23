"""Explain the persisted tree model using the exact fitted preprocessing pipeline.

Run `python main.py` first. SHAP values are for the model's 41 scaled input
features (the hybrid anomaly layer is not explained by this plot).
"""
import os
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import nids_core as N


def main():
    required = ["models/prep.pkl", "models/best_model.pkl", "models/model_metadata.pkl"]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Missing trained artifacts: " + ", ".join(missing) + ". Run `python main.py` first.")

    prep = joblib.load("models/prep.pkl")
    model = joblib.load("models/best_model.pkl")
    metadata = joblib.load("models/model_metadata.pkl")
    if metadata.get("feature_view") != "full":
        raise ValueError("SHAP script expects a model trained on the full 41-feature view.")

    test = N.read_nsl("dataset/KDDTest+.txt")
    # Use the training-fitted category mappings, scaler and PCA from the model pipeline.
    sample = test[N.FEATS].sample(n=min(100, len(test)), random_state=42)
    X = prep.transform(sample)["full"]
    explainer = shap.TreeExplainer(model)
    values = explainer(X)

    os.makedirs("results", exist_ok=True)
    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig("results/shap_explanation.png", dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary for {metadata['model_name']} using the fitted 41-feature preprocessing.")
    print("Note: this explains the supervised classifier, not the complete hybrid decision.")


if __name__ == "__main__":
    main()
