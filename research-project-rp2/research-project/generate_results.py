"""Creates the result figures/tables used in the presentation (saved in results/). Run:  python3 generate_results.py"""
import os, joblib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nids_core as N

BLUE, GREY, ORANGE, GREEN = "#1F4E79", "#7F8C8D", "#E67E22", "#2E7D32"
tr, te = N.read_nsl("dataset/KDDTrain+.txt"), N.read_nsl("dataset/KDDTest+.txt")
d = N.build_dataset(tr, te)
R = N.train_all(d); T = R["table"]
os.makedirs("models", exist_ok=True)
# Persist the exact preprocessing and fitted detector used by the reported results.
joblib.dump(d["prep"], "models/prep.pkl")
joblib.dump(R["models"][R["hybrid_base"]], "models/best_model.pkl")
joblib.dump(R["det"], "models/isolation_forest.pkl")
joblib.dump({"model_name": R["hybrid_base"], "feature_view": N.MODEL_VIEW[R["hybrid_base"]],
             "hybrid_base": R["hybrid_base"], "anomaly_quantile": N.ANOMALY_QUANTILE,
             "score_note": "Scores are decision/risk scores, not calibrated probabilities."},
            "models/model_metadata.pkl")
T.round(4).to_csv("results/metrics_all_detectors.csv")

# 1. all detectors
fig, ax = plt.subplots(figsize=(10, 4)); w = 0.2
for i, (m, c) in enumerate(zip(["Accuracy", "Precision", "Recall", "F1"], [BLUE, "#2F7DB8", ORANGE, GREEN])):
    ax.bar(np.arange(len(T)) + (i - 1.5) * w, T[m], w, label=m, color=c)
ax.set_xticks(range(len(T))); ax.set_xticklabels([s.replace(" (", "\n(") for s in T.index], fontsize=8); ax.set_ylim(0, 1.2); ax.legend(ncol=4)
ax.set_title("Detector comparison on the official test set (KDDTest+)"); fig.tight_layout(); fig.savefig("results/model_comparison.png", dpi=160); plt.close()

# 2. baseline vs hybrid
b, h = R["hybrid_base"], "HYBRID (classifier + anomaly)"
fig, ax = plt.subplots(figsize=(6.5, 3.8)); x = np.arange(4); ms = ["Accuracy", "Precision", "Recall", "F1"]
ax.bar(x - 0.2, T.loc[b, ms], 0.4, label=f"{b} only", color=GREY); ax.bar(x + 0.2, T.loc[h, ms], 0.4, label="Hybrid (classifier + anomaly layer)", color=BLUE)
for i, m in enumerate(ms):
    ax.text(i - 0.2, T.loc[b, m] + .01, f"{T.loc[b, m]:.2f}", ha="center", fontsize=8); ax.text(i + 0.2, T.loc[h, m] + .01, f"{T.loc[h, m]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_ylim(0, 1.1); ax.legend(fontsize=8); ax.set_title("Adding the anomaly layer"); fig.tight_layout(); fig.savefig("results/hybrid_vs_classifier.png", dpi=160); plt.close()

# 3. attack types
le, mm = N.train_multi(d); rec = {k: N.per_class_recall(le, m, d) for k, m in mm.items()}
joblib.dump(le, "models/attack_type_encoder.pkl")
joblib.dump(mm, "models/attack_type_models.pkl")
df = pd.DataFrame({k: v[0] for k, v in rec.items()}); df.loc["Macro-F1"] = [v[1] for v in rec.values()]; df.round(4).to_csv("results/attack_type_recall.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.8)); x = np.arange(5)
ax.bar(x - 0.2, df.loc[N.CLASSES, "Baseline"], 0.4, label="Baseline", color=GREY); ax.bar(x + 0.2, df.loc[N.CLASSES, "Class-weighted"], 0.4, label="Class-weighted", color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(N.CLASSES); ax.set_ylim(0, 1.05); ax.set_ylabel("Detection rate"); ax.legend(); ax.set_title("Detection rate per traffic class"); fig.tight_layout(); fig.savefig("results/attack_type_detection.png", dpi=160); plt.close()

# 4. PCA experiment
ab = N.pca_ablation(d); ab.round(4).to_csv("results/pca_experiment.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.8)); names = list(N.MODEL_VIEW); x = np.arange(4)
ax.bar(x - 0.2, [ab.loc[(n, "PCA-20"), "Accuracy"] for n in names], 0.4, label="PCA (20 features)", color=ORANGE); ax.bar(x + 0.2, [ab.loc[(n, "All 41"), "Accuracy"] for n in names], 0.4, label="All 41 features", color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0.6, 0.9); ax.legend(); ax.set_ylabel("Accuracy"); ax.set_title("Effect of PCA on each model"); fig.tight_layout(); fig.savefig("results/pca_experiment.png", dpi=160); plt.close()

# 5. threshold trade-off
s = N.score(R["models"]["XGBoost"], d["te"]["full"]); ths = np.linspace(0.02, 0.98, 49)
mt = pd.DataFrame([N.metrics(d["y_te"], s, t) for t in ths], index=ths)
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.plot(ths, mt.Precision, label="Precision", color=BLUE); ax.plot(ths, mt.Recall, label="Recall", color=ORANGE); ax.plot(ths, mt.F1, label="F1", color=GREEN)
ax.set_xlabel("Attack threshold"); ax.set_title("Sensitivity trade-off (XGBoost)"); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("results/threshold_tradeoff.png", dpi=160); plt.close()

# 6. confusion matrix of hybrid
pred = N.hybrid_flag(R["models"][b], R["det"], d["te"]["full"]); cm = N.confusion_matrix(d["y_te"], pred)
fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.imshow(cm, cmap="Blues"); labs = ["Normal", "Attack"]
ax.set_xticks([0, 1]); ax.set_xticklabels(labs); ax.set_yticks([0, 1]); ax.set_yticklabels(labs); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Hybrid detector", fontsize=10)
for i in range(2):
    for j in range(2): ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.tight_layout(); fig.savefig("results/confusion_matrix_hybrid.png", dpi=160); plt.close()

# 7. feature importance
fi = N.feature_importance(d); fig, ax = plt.subplots(figsize=(6.5, 3.8)); fi[::-1].plot.barh(ax=ax, color=BLUE); ax.set_title("Most important traffic features"); fig.tight_layout(); fig.savefig("results/feature_importance.png", dpi=160); plt.close()
print(T.round(3).to_string()); print(df.round(3).to_string()); print(ab.round(3).to_string())
