"""Core logic for the Network Anomaly Detection project (used by dashboard/app.py and generate_results.py)."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

COLS = ['duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent','hot',
 'num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root','num_file_creations',
 'num_shells','num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count','srv_count',
 'serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate',
 'srv_diff_host_rate','dst_host_count','dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
 'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate',
 'dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty']
FEATS, CATS = COLS[:41], ['protocol_type', 'service', 'flag']
CLASSES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
_A = {'DoS': 'back land neptune pod smurf teardrop mailbomb processtable udpstorm apache2 worm',
      'Probe': 'satan ipsweep nmap portsweep mscan saint',
      'R2L': 'guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named',
      'U2R': 'buffer_overflow loadmodule rootkit perl sqlattack xterm ps', 'Normal': 'normal'}
ATTACK_MAP = {a: k for k, v in _A.items() for a in v.split()}
ANOMALY_QUANTILE = 0.95   # fixed in advance: flag the 5% most unusual vs. normal training traffic (not tuned on test data)


def read_nsl(src):
    """Read an NSL-KDD file (no header, 41 features + label + difficulty)."""
    df = pd.read_csv(src, names=COLS, header=None)
    if df.shape[1] != 43 or df['label'].isna().any() or str(df.iloc[0, 0]).strip().lower() == 'duration':
        raise ValueError("File is not in NSL-KDD format (expected 43 comma-separated columns, no header row).")
    return df


def read_traffic(src):
    """Read a user-uploaded traffic CSV/TXT: with or without header, 41 to 43 columns. Returns (features_df, labels_or_None)."""
    raw = pd.read_csv(src, header=None, dtype=str)
    if str(raw.iloc[0, 0]).strip().lower() == 'duration':      # first row is a header
        raw = raw.iloc[1:].reset_index(drop=True)
    n = raw.shape[1]
    if n not in (41, 42, 43):
        raise ValueError(f"Expected 41 features (+ optional label, difficulty) but file has {n} columns.")
    raw.columns = COLS[:n]
    num = [c for c in FEATS if c not in CATS]
    converted = raw[num].apply(pd.to_numeric, errors='coerce')
    invalid = converted.isna() | ~np.isfinite(converted)
    if invalid.any().any():
        bad_cols = invalid.columns[invalid.any()].tolist()
        bad_rows = (invalid.any(axis=1)).sum()
        raise ValueError(
            f"Traffic file contains {bad_rows} row(s) with missing or non-numeric values "
            f"in numeric feature(s): {', '.join(bad_cols)}. Correct these values and retry."
        )
    raw[num] = converted
    for col in CATS:
        if raw[col].isna().any() or raw[col].str.strip().eq('').any():
            raise ValueError(f"Traffic file contains an empty value in categorical feature '{col}'.")
    labels = raw['label'].str.strip() if n >= 42 else None
    return raw[FEATS].copy(), labels


class Prep:
    """Encode -> scale -> (optionally) PCA. Fitted on training data only."""
    def __init__(self, k=20):
        self.k = k

    def fit(self, df):
        if not set(FEATS).issubset(df.columns):
            missing = sorted(set(FEATS) - set(df.columns))
            raise ValueError(f"Missing required NSL-KDD feature columns: {missing}")
        if len(df) < 2:
            raise ValueError("At least two training records are required.")
        if not 1 <= self.k <= min(len(df), len(FEATS)):
            raise ValueError(f"PCA component count must be between 1 and {min(len(df), len(FEATS))}.")
        self.enc = {c: {v: i for i, v in enumerate(sorted(df[c].astype(str).unique()))} for c in CATS}
        X = self._enc(df)
        self.sc = StandardScaler().fit(X)
        self.pca = PCA(self.k, random_state=42).fit(self.sc.transform(X))
        return self

    def _enc(self, df):
        X = df[FEATS].copy()
        for c in CATS:
            X[c] = X[c].astype(str).map(self.enc[c]).fillna(-1)
        return X.astype(float)

    def transform(self, df):
        """Returns dict of two views: 'full' (41 scaled features) and 'pca' (20 components)."""
        full = self.sc.transform(self._enc(df))
        return {'full': full, 'pca': self.pca.transform(full)}


def build_dataset(train_df, test_df, k=20):
    missing_train = set(FEATS + ['label']) - set(train_df.columns)
    missing_test = set(FEATS + ['label']) - set(test_df.columns)
    if missing_train or missing_test:
        raise ValueError(f"Dataset is missing required columns. Train: {sorted(missing_train)}; test: {sorted(missing_test)}")
    p = Prep(k).fit(train_df)
    return dict(prep=p, tr=p.transform(train_df), te=p.transform(test_df),
                y_tr=(train_df.label != 'normal').astype(int).values, y_te=(test_df.label != 'normal').astype(int).values,
                c_tr=train_df.label.map(ATTACK_MAP).fillna('Other').values, c_te=test_df.label.map(ATTACK_MAP).fillna('Other').values,
                test_raw=test_df.reset_index(drop=True))


# ---------- binary detection ----------
MODEL_VIEW = {'Naive Bayes': 'pca', 'SVM': 'pca', 'XGBoost': 'full', 'LightGBM': 'full'}   # which feature view each model uses


def score(m, X):
    """Attack score in [0,1]."""
    if hasattr(m, 'predict_proba'):
        return m.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-m.decision_function(X)))


def metrics(y, s, th=0.5):
    p = (s >= th).astype(int)
    return dict(Accuracy=accuracy_score(y, p), Precision=precision_score(y, p, zero_division=0),
                Recall=recall_score(y, p), F1=f1_score(y, p), AUC=roc_auc_score(y, s))


def make_models():
    return {'Naive Bayes': GaussianNB(), 'SVM': LinearSVC(max_iter=5000),
            'XGBoost': XGBClassifier(eval_metric='logloss', n_jobs=4, random_state=42), 'LightGBM': LGBMClassifier(verbosity=-1, n_jobs=4, random_state=42)}


def fit_anomaly(d):
    """Isolation Forest trained on NORMAL traffic only. Returns (iso, reference scores of normal training traffic)."""
    Xn = d['tr']['full'][d['y_tr'] == 0]
    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=4).fit(Xn)
    ref = np.sort(-iso.score_samples(Xn))
    return iso, ref


def anomaly_score(det, X):
    """0..1 — share of normal training traffic that looks LESS unusual than this record (high = unusual)."""
    iso, ref = det
    return np.searchsorted(ref, -iso.score_samples(X)) / len(ref)


def train_all(d, progress=None):
    """Train the 4 classifiers + anomaly layer. Returns dict with models, anomaly detector and the results table."""
    models, rows = make_models(), {}
    for i, (n, m) in enumerate(models.items()):
        v = MODEL_VIEW[n]
        m.fit(d['tr'][v], d['y_tr'])
        rows[n] = {**metrics(d['y_te'], score(m, d['te'][v])), 'Features': '20 (PCA)' if v == 'pca' else '41 (all)'}
        if progress: progress((i + 1) / 6, n)
    det = fit_anomaly(d)
    sa = anomaly_score(det, d['te']['full'])
    rows['Isolation Forest (anomaly only)'] = {**metrics(d['y_te'], sa, ANOMALY_QUANTILE), 'Features': '41 (all)'}
    if progress: progress(5 / 6, 'Isolation Forest')
    best_sup = max(['XGBoost', 'LightGBM'], key=lambda n: rows[n]['AUC'])
    hyb = hybrid_score(models[best_sup], det, d['te']['full'])
    pred = hybrid_flag(models[best_sup], det, d['te']['full'])
    rows['HYBRID (classifier + anomaly)'] = {'Accuracy': accuracy_score(d['y_te'], pred), 'Precision': precision_score(d['y_te'], pred),
                                             'Recall': recall_score(d['y_te'], pred), 'F1': f1_score(d['y_te'], pred),
                                             'AUC': roc_auc_score(d['y_te'], hyb), 'Features': '41 (all)'}
    if progress: progress(1.0, 'done')
    tbl = pd.DataFrame(rows).T
    num = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
    tbl[num] = tbl[num].astype(float)
    return dict(models=models, det=det, table=tbl, hybrid_base=best_sup)


def hybrid_score(clf, det, X):
    """Risk score 0..1 combining both layers: the higher of (classifier attack probability) and
    (anomaly score, rescaled so that the anomaly threshold sits exactly at 0.5)."""
    a, q = anomaly_score(det, X), ANOMALY_QUANTILE
    a_scaled = np.where(a <= q, a * 0.5 / q, 0.5 + 0.5 * (a - q) / (1 - q))
    return np.maximum(score(clf, X), a_scaled)


def hybrid_flag(clf, det, X):
    """Attack if the classifier says attack OR the anomaly layer says the traffic is unusual."""
    return (hybrid_score(clf, det, X) >= 0.5).astype(int)


def risk_level(r):
    return np.where(r >= 0.8, 'High', np.where(r >= 0.5, 'Medium', 'Low'))


# ---------- attack-type classification ----------
def train_multi(d):
    le = LabelEncoder().fit(CLASSES)
    y = le.transform(d['c_tr'])
    X = d['tr']['full']
    return le, {'Baseline': LGBMClassifier(verbosity=-1, n_jobs=4, random_state=42).fit(X, y),
                'Class-weighted': LGBMClassifier(verbosity=-1, class_weight='balanced', n_jobs=4, random_state=42).fit(X, y)}


def per_class_recall(le, m, d):
    pred = le.inverse_transform(m.predict(d['te']['full']))
    c = d['c_te']
    return {k: float((pred[c == k] == k).mean()) for k in CLASSES}, float(f1_score(c, pred, average='macro'))


def pca_ablation(d):
    """Exploratory PCA comparison on a deterministic stratified subset for runtime."""
    idx = np.arange(len(d['y_tr']))
    if len(idx) > 20000:
        fit_idx, _ = train_test_split(idx, train_size=20000, random_state=42,
                                      stratify=d['y_tr'])
    else:
        fit_idx = idx
    test_idx = np.arange(len(d['y_te']))
    if len(test_idx) > 8000:
        _, test_idx = train_test_split(test_idx, train_size=8000, random_state=42,
                                       stratify=d['y_te'])
    out = {}
    for n in MODEL_VIEW:
        for v, lab in (('pca', 'PCA-20'), ('full', 'All 41')):
            # A smaller estimator count keeps this secondary ablation practical;
            # primary benchmark results still use make_models() defaults.
            if n == 'Naive Bayes':
                m = GaussianNB()
            elif n == 'SVM':
                m = LinearSVC(max_iter=5000, dual='auto')
            elif n == 'XGBoost':
                m = XGBClassifier(n_estimators=30, eval_metric='logloss', n_jobs=4, random_state=42)
            else:
                m = LGBMClassifier(n_estimators=30, verbosity=-1, n_jobs=4, random_state=42)
            m.fit(d['tr'][v][fit_idx], d['y_tr'][fit_idx])
            r = metrics(d['y_te'][test_idx], score(m, d['te'][v][test_idx]))
            out[(n, lab)] = {'Accuracy': r['Accuracy'], 'F1': r['F1']}
    return pd.DataFrame(out).T


def feature_importance(d, top=12):
    
    idx = np.arange(len(d['y_tr']))
    if len(idx) > 30000:
        idx, _ = train_test_split(idx, train_size=30000, random_state=42, stratify=d['y_tr'])
    m = XGBClassifier(n_estimators=50, eval_metric='logloss', n_jobs=4, random_state=42).fit(d['tr']['full'][idx], d['y_tr'][idx])
    return pd.Series(m.feature_importances_, index=FEATS).sort_values(ascending=False).head(top)
