import os, sys, time
from datetime import datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import nids_core as N

st.set_page_config(page_title="Network Anomaly Detection", page_icon="🛡️", layout="wide")
ss = st.session_state
BLUE, RED, GREEN, GREY = "#1F4E79", "#C0392B", "#2E7D32", "#7F8C8D"
TRAIN_PATH, TEST_PATH = os.path.join(ROOT, "dataset", "KDDTrain+.txt"), os.path.join(ROOT, "dataset", "KDDTest+.txt")

st.markdown("""
<style>
.hero{background:linear-gradient(90deg,#1F4E79,#2F7DB8);padding:18px 24px;border-radius:12px;color:white;margin-bottom:14px}
.hero h1{color:white;margin:0;font-size:1.7rem} .hero p{margin:4px 0 0 0;opacity:.92}
.pill{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;font-weight:600}
</style>
<div class="hero"><h1>🛡️ Network Traffic Anomaly Detection &amp; Cyber Threat Analysis</h1>
<p> </p></div>
""", unsafe_allow_html=True) 


# ------------------------------------------------------------------ helpers
def load_frames(tr_src, te_src, sig):
    ss.train_df, ss.test_df, ss.sig = N.read_nsl(tr_src), N.read_nsl(te_src), sig
    for k in ("d", "R", "le", "multi", "batch"):
        ss.pop(k, None)


def cm_fig(cm, labels, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def detect(feats, mode):
    """Returns (risk score 0..1, scaled feature views). risk >= 0.5 means ATTACK."""
    X = ss.d["prep"].transform(feats)
    if mode.startswith("Hybrid"):
        return N.hybrid_score(ss.R["models"][ss.R["hybrid_base"]], ss.R["det"], X["full"]), X
    return N.score(ss.R["models"][mode], X[N.MODEL_VIEW[mode]]), X


def attack_types(X, flagged):
    pred = ss.le.inverse_transform(ss.multi["Class-weighted"].predict(X["full"]))
    return np.where(~flagged, "-", np.where(pred == "Normal", "Unusual (unknown type)", pred))


def actual_labels(lbl):
    return lbl.map(lambda x: N.ATTACK_MAP.get(x, "Other")).values


def style_rows(df):
    def f(r):
        c = "background-color:#fdecea" if r["Result"] == "ATTACK" else ""
        return [c] * len(r)
    return df.style.apply(f, axis=1)


# ------------------------------------------------------------------ sidebar: workflow steps 1 & 2
sb = st.sidebar
sb.header("① Load datasets")
tr_f = sb.file_uploader("Training file (KDDTrain+.txt)", type=["txt", "csv"])
te_f = sb.file_uploader("Test file (KDDTest+.txt)", type=["txt", "csv"])
if os.path.exists(TRAIN_PATH) and os.path.exists(TEST_PATH):
    if sb.button("Use built-in NSL-KDD files", key="btn_builtin"):
        load_frames(TRAIN_PATH, TEST_PATH, ("builtin",))
if tr_f is not None and te_f is not None:
    sig = (tr_f.name, tr_f.size, te_f.name, te_f.size)
    if ss.get("sig") != sig:
        try:
            load_frames(tr_f, te_f, sig)
        except Exception as e:
            sb.error(f"Could not read files: {e}")
loaded = "train_df" in ss
if loaded:
    sb.success(f"Loaded: {len(ss.train_df):,} train · {len(ss.test_df):,} test records")

sb.header("② Preprocess & train")
sb.caption("Encodes, scales, reduces (PCA) and trains 4 classifiers + anomaly layer + attack-type model.")
run = sb.button("Preprocess & train all models", key="btn_train", disabled=not loaded)
status = sb.empty()
if "R" in ss:
    status.success("Models trained ✔")

if run:
    prog, msg = st.progress(0.0), st.empty()
    msg.info("Preprocessing (encode → scale → PCA)…")
    ss.d = N.build_dataset(ss.train_df, ss.test_df)

    def cb(p, name):
        prog.progress(min(p * 0.75, 0.75)); msg.info(f"Trained: {name}")
    ss.R = N.train_all(ss.d, cb)
    msg.info("Training attack-type model…"); prog.progress(0.85)
    ss.le, ss.multi = N.train_multi(ss.d)
    prog.progress(1.0); msg.success("All models trained. Explore the tabs below.")
    status.success("Models trained ✔")

sb.markdown("---")
sb.caption("③ Compare → ④ Attack types → ⑤ Analyze new traffic → ⑥ Live monitor")

# ------------------------------------------------------------------ tabs
t_data, t_cmp, t_type, t_batch, t_live, t_about = st.tabs(
    ["📊 Dataset", "🤖 Model Comparison", "🎯 Attack Types", "📁 Analyze New Traffic", "🚨 Live Monitor", "ℹ️ About"])

with t_data:
    if not loaded:
        st.info("👈 Start here: upload the training and test files in the sidebar (or use the built-in NSL-KDD files), then click **Preprocess & train all models**.")
    else:
        tr, te = ss.train_df, ss.test_df
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Training records", f"{len(tr):,}"); c2.metric("Test records", f"{len(te):,}")
        c3.metric("Features", 41); c4.metric("Attack share (train)", f"{(tr.label != 'normal').mean():.0%}")
        ct = pd.DataFrame({"Train": tr.label.map(N.ATTACK_MAP).fillna("Other").value_counts(),
                           "Test": te.label.map(N.ATTACK_MAP).fillna("Other").value_counts()}).reindex(N.CLASSES + ["Other"]).dropna(how="all").fillna(0).astype(int)
        fig, ax = plt.subplots(figsize=(7, 3.4)); x = np.arange(len(ct))
        ax.bar(x - 0.2, ct.Train, 0.4, label="Train", color=BLUE); ax.bar(x + 0.2, ct.Test, 0.4, label="Test", color="#E67E22")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(ct.index); ax.set_ylabel("Records (log scale)"); ax.legend()
        for i, (a, b) in enumerate(zip(ct.Train, ct.Test)):
            ax.text(i - 0.2, a * 1.1, f"{a:,}", ha="center", fontsize=8); ax.text(i + 0.2, b * 1.1, f"{b:,}", ha="center", fontsize=8)
        ax.set_title("Traffic classes in the dataset"); fig.tight_layout()
        l, r = st.columns([3, 2])
        l.pyplot(fig)
        r.markdown("**What this shows**\n\n- Normal, DoS and Probe have thousands of examples.\n- **R2L and U2R are rare** in training (995 and 52 records), so models struggle to learn them.\n- The test set also contains attack variants not present in training, which is why test accuracy is lower than training accuracy.")
        with st.expander("Preview raw data"):
            st.dataframe(tr.head(20))

with t_cmp:
    if "R" not in ss:
        st.info("Train the models first (sidebar, step ②).")
    else:
        R, d = ss.R, ss.d
        T = R["table"].copy()
        best = T["F1"].astype(float).idxmax()
        base = R["hybrid_base"]
        st.success(f"Best detector by F1-score: **{best}** (F1 {T.loc[best, 'F1']:.3f}).  "
                   f"Hybrid vs its base classifier ({base}): accuracy {T.loc[base, 'Accuracy']:.1%} → {T.loc['HYBRID (classifier + anomaly)', 'Accuracy']:.1%}, "
                   f"recall {T.loc[base, 'Recall']:.1%} → {T.loc['HYBRID (classifier + anomaly)', 'Recall']:.1%}.")
        num = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
        st.dataframe(T.style.format({c: "{:.3f}" for c in num}).highlight_max(subset=num, color="#d5f0dc"))
        st.caption("Precision = of the traffic flagged as attack, how much really was. Recall = of all real attacks, how many were caught. F1 balances both. "
                   "AUC = how well the model ranks attacks above normal traffic. Hybrid = classifier OR anomaly layer flags the record. "
                   "Displayed hybrid risk scores are decision scores, not calibrated attack probabilities.")
        fig, ax = plt.subplots(figsize=(10, 3.6)); w = 0.2
        for i, (m, col) in enumerate(zip(["Accuracy", "Precision", "Recall", "F1"], [BLUE, "#2F7DB8", "#E67E22", GREEN])):
            ax.bar(np.arange(len(T)) + (i - 1.5) * w, T[m].astype(float), w, label=m, color=col)
        ax.set_xticks(range(len(T))); ax.set_xticklabels([s.replace(" (", "\n(") for s in T.index], fontsize=8); ax.set_ylim(0, 1.2); ax.legend(ncol=4, fontsize=8)
        ax.set_title("All detectors on the official test set"); fig.tight_layout(); st.pyplot(fig)

        st.subheader("Sensitivity explorer")
        st.caption("Security teams choose how sensitive a detector should be. Move the slider: lower threshold → more attacks caught (higher recall) but more false alarms.")
        c1, c2 = st.columns([1, 2])
        mname = c1.selectbox("Model", list(N.MODEL_VIEW), index=2)
        th = c1.slider("Attack threshold", 0.02, 0.98, 0.50, 0.02)
        s = N.score(R["models"][mname], d["te"][N.MODEL_VIEW[mname]]); mm = N.metrics(d["y_te"], s, th)
        c1.metric("Accuracy", f"{mm['Accuracy']:.1%}"); c1.metric("Recall (attacks caught)", f"{mm['Recall']:.1%}"); c1.metric("Precision", f"{mm['Precision']:.1%}")
        cm = N.confusion_matrix(d["y_te"], (s >= th).astype(int))
        c2.pyplot(cm_fig(cm, ["Normal", "Attack"], f"{mname} @ threshold {th:.2f}"))

        with st.expander("Experiment: does PCA help? (runs 8 quick trainings)"):
            if st.button("Run PCA experiment", key="btn_pca"):
                ss.abl = N.pca_ablation(d)
            if "abl" in ss:
                st.dataframe(ss.abl.style.format("{:.3f}"))
                st.caption("PCA helps Naive Bayes (which assumes independent features) but slightly hurts tree-based models, which handle all 41 features well. "
                           "That is why this system gives each model the feature set it works best with.")
        with st.expander("Which traffic features matter most?"):
            if st.button("Compute feature importance", key="btn_fi"):
                ss.fi = N.feature_importance(d)
            if "fi" in ss:
                fig, ax = plt.subplots(figsize=(6, 3.4)); ss.fi[::-1].plot.barh(ax=ax, color=BLUE); ax.set_title("Top features (XGBoost, all 41 features)"); fig.tight_layout(); st.pyplot(fig)

with t_type:
    if "R" not in ss:
        st.info("Train the models first (sidebar, step ②).")
    else:
        d, le, mm = ss.d, ss.le, ss.multi
        st.markdown("Beyond *Normal vs Attack*: the system also names the **type** of attack — **DoS** (flooding), **Probe** (scanning), **R2L** (remote password/access attacks) and **U2R** (privilege escalation).")
        rec = {k: N.per_class_recall(le, m, d) for k, m in mm.items()}
        df = pd.DataFrame({k: v[0] for k, v in rec.items()}); df.loc["Macro-F1"] = [v[1] for v in rec.values()]
        c1, c2 = st.columns([3, 2])
        fig, ax = plt.subplots(figsize=(7, 3.5)); x = np.arange(len(N.CLASSES))
        ax.bar(x - 0.2, df.loc[N.CLASSES, "Baseline"], 0.4, label="Baseline", color=GREY); ax.bar(x + 0.2, df.loc[N.CLASSES, "Class-weighted"], 0.4, label="Class-weighted (imbalance fix)", color=BLUE)
        ax.set_xticks(x); ax.set_xticklabels(N.CLASSES); ax.set_ylim(0, 1.05); ax.set_ylabel("Detection rate (recall)"); ax.legend(fontsize=8); ax.set_title("Detection rate per traffic class"); fig.tight_layout()
        c1.pyplot(fig)
        c2.dataframe(df.style.format("{:.3f}"))
        c2.caption("Class weighting gives rare classes more importance while training.")
        yp = le.inverse_transform(mm["Class-weighted"].predict(d["te"]["full"]))
        st.pyplot(cm_fig(N.confusion_matrix(d["c_te"], yp, labels=N.CLASSES), N.CLASSES, "Attack-type confusion matrix (class-weighted)"))
        st.info("Honest reading: class weighting improves Probe and U2R detection and the macro-F1 score, but **R2L stays hard** — the test set contains R2L attack variants that never appear in training. "
                "This is the limitation the anomaly layer and future work (more modern datasets) address.")

with t_batch:
    if "R" not in ss:
        st.info("Train the models first (sidebar, step ②).")
    else:
        st.markdown("Analyze **new traffic** — upload a file of connection records and the system labels each one. Records must use the same 41 features (a label column is optional).")
        st.caption("Risk scores are model/anomaly decision scores for ranking and thresholding; they are not calibrated probabilities of an attack.")
        c1, c2, c3 = st.columns([2, 1, 1])
        up = c1.file_uploader("Upload traffic file (.txt / .csv)", type=["txt", "csv"], key="traffic_up")
        smp = ss.test_df.sample(300, random_state=7)[N.FEATS]
        c2.download_button("⬇ Sample file (300 unlabeled records)", smp.to_csv(index=False, header=False).encode(), "sample_traffic.csv", "text/csv")
        if c3.button("Run demo on 300 test records", key="btn_demo"):
            s2 = ss.test_df.sample(300, random_state=11)
            ss.batch = dict(feats=s2[N.FEATS].reset_index(drop=True), lbl=s2.label.reset_index(drop=True), src="demo sample of the test set")
        if up is not None:
            try:
                f, l = N.read_traffic(up); ss.batch = dict(feats=f, lbl=l, src=up.name)
            except Exception as e:
                st.error(f"Could not read file: {e}")
        mode = st.selectbox("Detector", ["Hybrid (recommended)"] + list(N.MODEL_VIEW), key="batch_mode")
        if "batch" in ss:
            b = ss.batch; risk, X = detect(b["feats"], mode); flag = risk >= 0.5
            out = pd.DataFrame({"Record": np.arange(len(risk)), "Protocol": b["feats"].protocol_type.values, "Service": b["feats"].service.values,
                                "Result": np.where(flag, "ATTACK", "Normal"), "Attack type": attack_types(X, flag),
                                "Risk score": np.round(risk, 3), "Risk level": N.risk_level(risk)})
            if b["lbl"] is not None:
                out["Actual"] = actual_labels(b["lbl"]); out["Correct?"] = np.where((out["Actual"] != "Normal") == flag, "✓", "✗")
            st.markdown(f"**Source:** {b['src']} · **Detector:** {mode}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Records analyzed", f"{len(out):,}"); m2.metric("Normal", f"{(~flag).sum():,}"); m3.metric("Attacks flagged", f"{flag.sum():,}")
            if b["lbl"] is not None:
                m4.metric("Agreement with true labels", f"{(out['Correct?'] == '✓').mean():.1%}")
            else:
                m4.metric("Attack share", f"{flag.mean():.0%}")
            cc1, cc2 = st.columns([1, 2])
            cc1.bar_chart(out[out.Result == "ATTACK"]["Attack type"].value_counts()) if flag.any() else cc1.info("No attacks flagged.")
            cc2.dataframe(style_rows(out.sort_values("Risk score", ascending=False).head(300)))
            st.download_button("⬇ Download full results (CSV)", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")

with t_live:
    if "R" not in ss:
        st.info("Train the models first (sidebar, step ②).")
    else:
        st.markdown("**Simulated real-time monitoring.** Connection records are replayed one by one at the chosen speed; each is scored instantly by the hybrid detector and alerts appear as they happen. "
                    "*(This replays dataset records as a stream — it does not capture live network packets.)*")
        c1, c2, c3 = st.columns(3)
        n = c1.slider("Records to stream", 50, 500, 150, 10, key="live_n")
        speed = c2.slider("Speed (records / second)", 5, 100, 20, 5, key="live_speed")
        go = c3.button("▶ Start live monitoring", key="btn_live")
        ph_m, ph_c, ph_a, ph_p = st.empty(), st.empty(), st.empty(), st.empty()
        if go:
            te = ss.test_df; idx = np.random.default_rng(int(time.time()) % 10000).choice(len(te), n, replace=False); sub = te.iloc[idx].reset_index(drop=True)
            risk, X = detect(sub[N.FEATS], "Hybrid (recommended)"); flag = risk >= 0.5; typ = attack_types(X, flag); act = actual_labels(sub.label)
            step = max(1, speed // 5); alerts, seen_attacks, correct = [], 0, 0
            for i in range(0, n, step):
                j = min(n, i + step)
                for k in range(i, j):
                    correct += int((act[k] != "Normal") == flag[k])
                    if flag[k]:
                        seen_attacks += 1
                        alerts.append({"Time": datetime.now().strftime("%H:%M:%S"), "Record": int(idx[k]), "Protocol": sub.protocol_type[k], "Service": sub.service[k],
                                       "Risk": round(float(risk[k]), 2), "Level": N.risk_level(np.array([risk[k]]))[0], "Type": typ[k], "Actual": act[k]})
                with ph_m.container():
                    a, b_, c_, d_ = st.columns(4)
                    a.metric("Processed", f"{j}/{n}"); b_.metric("Alerts raised", seen_attacks); c_.metric("Alert rate", f"{seen_attacks / j:.0%}"); d_.metric("Agreement with truth", f"{correct / j:.0%}")
                ph_c.line_chart(pd.DataFrame({"Risk score": risk[max(0, j - 80):j]}))
                if alerts:
                    ph_a.dataframe(pd.DataFrame(alerts[::-1][:10]))
                ph_p.progress(j / n)
                time.sleep(step / speed)
            st.success(f"Monitoring finished: {seen_attacks} alerts in {n} records.")

with t_about:
    st.markdown("""
### Workflow
1. **Upload** training + test files → 2. **Preprocess** (encode text columns, scale, PCA) → 3. **Train** 4 classifiers (Naive Bayes, SVM, XGBoost, LightGBM)
→ 4. **Anomaly layer** (Isolation Forest learns *normal* traffic only) → 5. **Hybrid decision** (attack if classifier OR anomaly layer flags it)
→ 6. **Attack-type model** (DoS / Probe / R2L / U2R) → 7. **Analyze new traffic** or **live monitor** → risk score, level and type for each record.

### Why hybrid?
Classifiers recognise attacks they were trained on. The Isolation Forest flags traffic that simply *looks unusual*, so it can catch variants the classifier never saw.
The anomaly threshold is fixed in advance (95th percentile of normal training traffic) — it is not tuned on the test set. The combined score is a decision/risk score, not a calibrated attack probability.

### Dataset
NSL-KDD (KDDTrain+ / KDDTest+). Limitation: it is an older benchmark; future work is to repeat the study on UNSW-NB15 or CIC-IDS2017.
""")
