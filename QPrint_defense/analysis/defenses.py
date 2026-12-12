"""Simulated countermeasures against QPrint's timing channel (drift-robust attackers only).

Level 2: host-calibrated timing attacker (reference circuit DR_1, measured clean by the attacker,
         excluded from evaluation), leave-one-device-out, HGB.
Level 1: timing-only paradigm attacker, leave-one-device-out, HGB.
Each defense transforms the execution time the attacker observes on the victim's device.
  non-adaptive attacker: trained on undefended telemetry
  adaptive attacker:     trained on telemetry with the same defense applied
Latency overhead = sum(t' - t) / sum(t) for defenses that delay execution; 0 for reporting-only noise.
"""
import sys, json, time, zlib
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.metrics import mutual_info_score

RNG_SEED = 0


# ----------------------------------------------------------------------------- defenses
def per_device(df, key, fn):
    out = df['execution_time_sec'].copy()
    for d, g in df.groupby('device_short_id'):
        out.loc[g.index] = fn(g, key)
    return out


def d_none(g, key, **kw):
    return g['execution_time_sec'].values


def d_constant(g, key, **kw):
    """Constant-time padding to the device's 99th-percentile inference time."""
    t = g['execution_time_sec'].values
    return np.maximum(t, np.quantile(t, 0.99))


def d_palette(g, key, k=5, **kw):
    """Palette-style cluster anonymization: k anonymity sets of workloads with similar timing
    (contiguous in median time); every inference is padded to its set's 99th-percentile time."""
    t = g['execution_time_sec']
    med = t.groupby(g[key]).median().sort_values()
    groups = np.array_split(med.index.values, k)
    target = {}
    for grp in groups:
        target.update({c: np.quantile(t[g[key].isin(grp)], 0.99) for c in grp})
    return np.maximum(t.values, g[key].map(target).values)


def d_bucket(g, key, r=2.0, **kw):
    """Predictive/bucketed mitigation: release at the next boundary of a geometric schedule."""
    t = g['execution_time_sec'].values
    b0 = t.min()
    return b0 * r ** np.ceil(np.log(t / b0) / np.log(r) - 1e-12)


def sensitivity(g, key):
    med = g['execution_time_sec'].groupby(g[key]).median()
    return med.max() - med.min()


def d_dpdelay(g, key, eps=1.0, delta=1e-3, seed=0, **kw):
    """NetShaper-style DP shaping: delay by a shifted, truncated Laplace amount (never early)."""
    t = g['execution_time_sec'].values
    b = sensitivity(g, key) / eps
    mu = b * np.log(1 / (2 * delta))            # shift so truncation at 0 happens with prob <= delta
    rng = np.random.default_rng(seed + zlib.crc32(str(g.name).encode()) % 100000)
    return t + np.maximum(0.0, mu + rng.laplace(0, b, len(t)))


def d_dpreport(g, key, eps=1.0, seed=0, **kw):
    """procfs d*-privacy style: Laplace noise on the reported value only (no added latency)."""
    t = g['execution_time_sec'].values
    b = sensitivity(g, key) / eps
    rng = np.random.default_rng(seed + 7 + zlib.crc32(str(g.name).encode()) % 100000)
    return np.maximum(1e-6, t + rng.laplace(0, b, len(t)))


def d_coarsen(g, key, gran=0.01, **kw):
    """Timer coarsening: reported time rounded up to a multiple of gran seconds."""
    t = g['execution_time_sec'].values
    return np.ceil(t / gran) * gran


DEFENSES = [("none", d_none, {}), ("constant-time", d_constant, {})]
DEFENSES += [(f"palette k={k}", d_palette, dict(k=k)) for k in (10, 5, 2)]
DEFENSES += [(f"bucket r={r}", d_bucket, dict(r=r)) for r in (1.25, 1.5, 2.0, 4.0)]
DEFENSES += [(f"dp-delay eps={e}", d_dpdelay, dict(eps=e)) for e in (0.5, 1.0, 2.0, 5.0)]
DEFENSES += [(f"dp-report eps={e}", d_dpreport, dict(eps=e)) for e in (0.5, 1.0, 2.0, 5.0)]
DEFENSES += [(f"coarsen {int(g*1000)}ms", d_coarsen, dict(gran=g)) for g in (0.001, 0.01, 0.1)]


def apply(df, key, fn, kw):
    out = df['execution_time_sec'].copy()
    for d, g in df.groupby('device_short_id'):
        g = g.copy(); g.name = d
        out.loc[g.index] = fn(g, key, **kw)
    return out


def overhead(df, tdef, fn):
    if fn in (d_dpreport, d_coarsen, d_none):
        return 0.0          # reporting-only transformations add no latency
    return float((tdef - df['execution_time_sec']).sum() / df['execution_time_sec'].sum() * 100)


# ----------------------------------------------------------------------------- attack
def run_lodo(df, feat_train, feat_test, target, proba=False, max_train=None):
    ys, ps, P, idx = [], [], [], []
    classes = np.sort(df[target].unique())
    for d in sorted(df.device_short_id.unique()):
        trm, tem = df.device_short_id != d, df.device_short_id == d
        Xtr, ytr = feat_train[trm], df.loc[trm, target]
        if max_train and trm.sum() > max_train:
            s = np.random.default_rng(0).choice(np.where(trm)[0], max_train, replace=False)
            Xtr, ytr = feat_train.iloc[s], df[target].iloc[s]
        clf = model('hgb').fit(Xtr, ytr)
        ys.append(df.loc[tem, target].values); ps.append(clf.predict(feat_test[tem])); idx.append(np.where(tem)[0])
        if proba:
            pp = clf.predict_proba(feat_test[tem]); full = np.zeros((tem.sum(), len(classes)))
            for j, c in enumerate(clf.classes_): full[:, np.searchsorted(classes, c)] = pp[:, j]
            P.append(full)
    out = dict(y=np.concatenate(ys), p=np.concatenate(ps), idx=np.concatenate(idx), classes=classes)
    if proba: out['P'] = np.concatenate(P)
    return out


def agg_acc(df, r, target, k=25):
    rng = np.random.default_rng(0); y, P, cls = r['y'], r['P'], r['classes']
    keys = df.iloc[r['idx']][['device_short_id', 'config']].astype(str).agg('|'.join, axis=1).values
    c = t = 0
    for ids in pd.Series(range(len(y))).groupby(keys).indices.values():
        ids = rng.permutation(ids); n = (len(ids) // k) * k
        if n == 0: continue
        ch = ids[:n].reshape(-1, k); pr = cls[P[ch].mean(1).argmax(1)]
        c += (pr == y[ch[:, 0]]).sum(); t += len(ch)
    return 100 * c / t


def main():
    out = {}
    # ---------------- Level 2 (calibrated)
    b = load_l2().reset_index(drop=True)
    REF = 'DR_1'
    half = b[b.config == REF].groupby('device_short_id').sample(frac=0.5, random_state=0)
    ref = half.groupby('device_short_id')['execution_time_sec'].median()   # attacker's own clean timing
    d = b[b.config != REF].reset_index(drop=True)
    refv = d.device_short_id.map(ref).values
    clean = pd.DataFrame({'t': np.log(d.execution_time_sec.values / refv)})
    for name, fn, kw in DEFENSES:
        t0 = time.time()
        tdef = apply(d, 'config', fn, kw)
        feat = pd.DataFrame({'t': np.log(tdef.values / refv)})
        ov = overhead(d, tdef, fn)
        for tgt in ('qubits', 'family'):
            ra = run_lodo(d, feat, feat, tgt, proba=True)            # adaptive
            rn = run_lodo(d, clean, feat, tgt)                         # non-adaptive
            res = dict(overhead=ov,
                       acc_adaptive=100 * accuracy_score(ra['y'], ra['p']),
                       bits_adaptive=mutual_info_score(ra['y'], ra['p']) / np.log(2),
                       acc_adaptive_k25=agg_acc(d, ra, tgt),
                       acc_nonadaptive=100 * accuracy_score(rn['y'], rn['p']))
            out[f'L2|{tgt}|{name}'] = res
            print(f'L2 {tgt:7s} {name:18s} ovh={ov:7.1f}%  adapt={res["acc_adaptive"]:5.1f} (k25 {res["acc_adaptive_k25"]:5.1f}, {res["bits_adaptive"]:.2f} bits)  non-adapt={res["acc_nonadaptive"]:5.1f}  [{time.time()-t0:.0f}s]', flush=True)
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'defenses.json'), 'w'), indent=1, default=float)
    # ---------------- Level 1 (timing only)
    a = load_l1().reset_index(drop=True)
    a['config'] = a['model_type'] + '|' + a['dataset']
    cleanA = pd.DataFrame({'t': np.log(a.execution_time_sec.values)})
    for name, fn, kw in DEFENSES:
        t0 = time.time()
        tdef = apply(a, 'config', fn, kw)
        feat = pd.DataFrame({'t': np.log(tdef.values)})
        ov = overhead(a, tdef, fn)
        ra = run_lodo(a, feat, feat, 'quantum', max_train=40000)
        rn = run_lodo(a, cleanA, feat, 'quantum', max_train=40000)
        res = dict(overhead=ov, acc_adaptive=100 * accuracy_score(ra['y'], ra['p']),
                   bits_adaptive=mutual_info_score(ra['y'], ra['p']) / np.log(2),
                   acc_nonadaptive=100 * accuracy_score(rn['y'], rn['p']))
        out[f'L1|quantum|{name}'] = res
        print(f'L1 paradigm {name:18s} ovh={ov:7.1f}%  adapt={res["acc_adaptive"]:5.1f} ({res["bits_adaptive"]:.2f} bits)  non-adapt={res["acc_nonadaptive"]:5.1f}  [{time.time()-t0:.0f}s]', flush=True)
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'defenses.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
