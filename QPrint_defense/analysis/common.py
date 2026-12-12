import os
import numpy as np, pandas as pd

# Folder with the two telemetry files (override with the QPRINT_DATA environment variable).
DATA = os.environ.get('QPRINT_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
LEVEL1_FILE = os.environ.get('QPRINT_L1', 'merged_all_telemetry.csv')
LEVEL2_FILE = os.environ.get('QPRINT_L2', 'merged_all_csv_files_26_devices.xlsx')


def _read(name):
    path = os.path.join(DATA, name)
    return pd.read_excel(path) if name.endswith(('.xlsx', '.xls')) else pd.read_csv(path, low_memory=False)

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score, precision_score, recall_score

L2_FEATS = ['execution_time_sec', 'cpu_usage_pct', 'cpu_clock_mhz', 'cpu_cores_used', 'ram_usage_pct',
            'memory_footprint_mb', 'cpu_energy_kwh', 'gpu_energy_kwh', 'ram_energy_kwh', 'total_energy_kwh',
            'watts_estimated']
L1_FEATS = ['execution_time_sec', 'cpu_usage_pct', 'cpu_clock_mhz', 'cpu_temp_c', 'cpu_cores_used',
            'ram_usage_pct', 'memory_footprint_mb', 'cpu_energy_kwh', 'ram_energy_kwh', 'total_energy_kwh']


def model(name, seed=0, n=150):
    m = {"rf": RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=seed, min_samples_leaf=2),
         "et": ExtraTreesClassifier(n_estimators=n, n_jobs=-1, random_state=seed, min_samples_leaf=2),
         "hgb": HistGradientBoostingClassifier(max_iter=200, random_state=seed),
         "gb": GradientBoostingClassifier(n_estimators=100, random_state=seed),
         "svm": SVC(kernel="rbf", probability=True, random_state=seed)}[name]
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), m)


def metrics(y, p):
    return dict(acc=100 * accuracy_score(y, p), prec=100 * precision_score(y, p, average="macro", zero_division=0),
                rec=100 * recall_score(y, p, average="macro", zero_division=0),
                f1=100 * f1_score(y, p, average="macro", zero_division=0),
                mcc=matthews_corrcoef(y, p), kappa=cohen_kappa_score(y, p))


def lodo(df, feats, target, dev="device_short_id", name="rf", proba=False, max_train=None, seed=0):
    """Leave-one-device-out. Returns pooled y, pred, per-device acc, and (optionally) probabilities."""
    ys, ps, idx, P, perdev = [], [], [], [], {}
    classes = np.sort(df[target].unique())
    for d in sorted(df[dev].unique()):
        tr, te = df[df[dev] != d], df[df[dev] == d]
        if max_train and len(tr) > max_train:
            tr = tr.sample(max_train, random_state=seed)
        clf = model(name, seed).fit(tr[feats], tr[target])
        pr = clf.predict(te[feats])
        ys.append(te[target].values); ps.append(pr); idx.append(te.index.values)
        perdev[d] = 100 * accuracy_score(te[target], pr)
        if proba:
            pp = clf.predict_proba(te[feats]); full = np.zeros((len(te), len(classes)))
            for j, c in enumerate(clf.classes_):
                full[:, np.searchsorted(classes, c)] = pp[:, j]
            P.append(full)
    out = dict(y=np.concatenate(ys), p=np.concatenate(ps), idx=np.concatenate(idx), perdev=perdev, classes=classes)
    if proba:
        out["P"] = np.concatenate(P)
    return out


def load_l2():
    b = _read(LEVEL2_FILE)
    b['device_short_id'] = b['device_short_id'].astype(str)
    b['ts'] = pd.to_datetime(b['timestamp'])
    b['qubits'] = b['n_qubits'].astype(int)
    b['family'] = b['circuit_type'].map({'RY_RZ_LINEAR': 'RY-RZ', 'RX_RY_RING': 'RX-RY',
                                         'HARDWARE_EFFICIENT_CZ': 'HE-CZ', 'DATA_REUPLOAD': 'DR'})
    b['config'] = b['family'] + '_' + b['qubits'].astype(str)
    return b


def load_l1():
    a = _read(LEVEL1_FILE)
    a['device_short_id'] = a['device_short_id'].astype(str)
    a['quantum'] = a['quantum_computing'].astype(int)
    a['ts'] = pd.to_datetime(a['timestamp'])
    return a
