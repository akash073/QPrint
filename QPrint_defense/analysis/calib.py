import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import spearmanr
b=load_l2()
out={}
# --- gate count vs timing (per device, per-config medians)
rows=[]
for d,g in b.groupby('device_short_id'):
    m=g.groupby('config').agg(t=('execution_time_sec','median'),gates=('total_gates','first'),q=('qubits','first'),
                              mem=('memory_footprint_mb','median'))
    rows.append(dict(dev=d,rho_gates=spearmanr(m.t,m.gates).correlation,rho_q=spearmanr(m.t,m.q).correlation))
r=pd.DataFrame(rows); out['rho_time_gates_median']=r.rho_gates.median(); out['rho_time_qubits_median']=r.rho_q.median()
out['rho_time_gates_iqr']=[r.rho_gates.quantile(.25),r.rho_gates.quantile(.75)]
out['rho_time_qubits_iqr']=[r.rho_q.quantile(.25),r.rho_q.quantile(.75)]
print('Spearman time~gates median %.2f IQR %s | time~qubits median %.2f IQR %s'%(out['rho_time_gates_median'],np.round(out['rho_time_gates_iqr'],2),out['rho_time_qubits_median'],np.round(out['rho_time_qubits_iqr'],2)),flush=True)

# --- calibration: attacker times its own reference circuit (RY-RZ, 1 qubit) on the victim host
ref=b[b.config=='RY-RZ_1'].groupby('device_short_id')['execution_time_sec'].median()
b['t_rel']=np.log(b['execution_time_sec']/b['device_short_id'].map(ref))
b['t_log']=np.log(b['execution_time_sec'])
TN=['t_rel']
for tgt in ['qubits','family']:
    for m in ['et','hgb']:
        rr=lodo(b,TN,tgt,name=m,proba=True); mm=metrics(rr['y'],rr['p']); pdv=np.array(list(rr['perdev'].values()))
        out[f'calib|{tgt}|{m}']=dict(**mm,dev_std=pdv.std())
        print(f'calibrated timing {tgt} {m} acc={mm["acc"]:.1f} kappa={mm["kappa"]:.3f} devstd={pdv.std():.1f}',flush=True)
        # multi-observation aggregation (average probabilities over k inferences of the same config on the same device)
        rng=np.random.default_rng(0); y=b.loc[rr['idx'],tgt].values; P=rr['P']; cls=rr['classes']
        grp=pd.Series(range(len(rr['idx']))).groupby([b.loc[rr['idx'],'device_short_id'].values,b.loc[rr['idx'],'config'].values]).indices
        for k in [1,5,10,25,50]:
            c=t=0
            for ids in grp.values():
                ids=rng.permutation(ids); n=(len(ids)//k)*k
                if n==0: continue
                ch=ids[:n].reshape(-1,k); pr=cls[P[ch].mean(1).argmax(1)]
                c+=(pr==y[ch[:,0]]).sum(); t+=len(ch)
            out[f'agg|calib|{tgt}|{m}|{k}']=100*c/t
        print('   k-agg:',{k:round(out[f"agg|calib|{tgt}|{m}|{k}"],1) for k in [1,5,10,25,50]},flush=True)

# --- matched hardware, timing only: per device, train on first half of each config's inferences, test on second half
for tgt in ['qubits','family']:
    accs=[]; accs_cal=[]
    for d,g in b.groupby('device_short_id'):
        g=g.sort_values('ts'); g['pos']=g.groupby('config').cumcount(); n=g.groupby('config')['pos'].transform('max')
        tr=g[g.pos<=n/2]; te=g[g.pos>n/2]
        clf=model('hgb').fit(tr[['t_log']],tr[tgt]); accs.append(100*accuracy_score(te[tgt],clf.predict(te[['t_log']])))
    out[f'matched|{tgt}']=dict(mean=float(np.mean(accs)),std=float(np.std(accs)),min=float(np.min(accs)),max=float(np.max(accs)))
    print(f'matched hardware timing-only {tgt}: mean {np.mean(accs):.1f} std {np.std(accs):.1f} min {np.min(accs):.1f} max {np.max(accs):.1f}',flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'calib_l2.json'),'w'),indent=1,default=float)
