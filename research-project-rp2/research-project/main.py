"""Canonical command-line training entry point. Uses the same pipeline as the dashboard."""
import os
import joblib
import pandas as pd
import nids_core as N


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    train = N.read_nsl("dataset/KDDTrain+.txt")
    test = N.read_nsl("dataset/KDDTest+.txt")
    data = N.build_dataset(train, test)
    result = N.train_all(data, progress=lambda p, name: print(f"[{p:5.1%}] {name}"))
    label_encoder, multi_models = N.train_multi(data)

    joblib.dump(data["prep"], "models/prep.pkl")
    joblib.dump(result["models"][result["hybrid_base"]], "models/best_model.pkl")
    joblib.dump(result["det"], "models/isolation_forest.pkl")
    joblib.dump(label_encoder, "models/attack_type_encoder.pkl")
    joblib.dump(multi_models, "models/attack_type_models.pkl")
    joblib.dump({"model_name": result["hybrid_base"],
                 "feature_view": N.MODEL_VIEW[result["hybrid_base"]],
                 "hybrid_base": result["hybrid_base"],
                 "anomaly_quantile": N.ANOMALY_QUANTILE,
                 "score_note": "Scores are decision/risk scores, not calibrated probabilities."},
                "models/model_metadata.pkl")
    result["table"].to_csv("results/metrics_all_detectors.csv")
    print("\nEvaluation on KDDTest+:")
    print(result["table"].round(4).to_string())
    print("\nSaved fitted preprocessing, models, metadata and metrics.")


if __name__ == "__main__":
    main()
