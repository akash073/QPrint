import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
b=load_l2(); out={}
# 1. run-order drift of memory footprint (per device, by run position of config)
b['order']=b.groupby('device_short_id')['ts'].rank(method='first')
cfgpos=b.groupby(['device_short_id','config'])['order'].mean().groupby(level=0).rank().rename('pos')
m=b.groupby(['device_short_id','config'])['memory_footprint_mb'].median().to_frame().join(cfgpos)
drift={}
for d,g in m.groupby(level=0):
    g=g.sort_values('pos'); drift[d]=dict(pos=g.pos.tolist(),mem=(g.memory_footprint_mb-g.memory_footprint_mb.iloc[0]).tolist())
out['drift']=drift
# 2. timing vs gates: relative time to device's RY-RZ_1 median, per config median across devices with IQR
ref=b[b.config=='RY-RZ_1'].groupby('device_short_id')['execution_time_sec'].median()
b['rel']=b['execution_time_sec']/b['device_short_id'].map(ref)
pc=b.groupby(['device_short_id','config']).agg(rel=('rel','median'),gates=('total_gates','first'),fam=('family','first'),q=('qubits','first')).reset_index()
agg=pc.groupby('config').agg(med=('rel','median'),q25=('rel',lambda x:x.quantile(.25)),q75=('rel',lambda x:x.quantile(.75)),gates=('gates','first'),fam=('fam','first'),q=('q','first')).reset_index()
out['timing_gates']=agg.to_dict(orient='records')
out['device_speed']=(ref/ref.min()).sort_values().tolist()
# 3. per-device accuracy: unseen timing-only, calibrated (DR_1 ref excluded), matched hardware
REF='DR_1'; half=b[b.config==REF].groupby('device_short_id').sample(frac=0.5,random_state=0)
r2=half.groupby('device_short_id')['execution_time_sec'].median()
d=b[b.config!=REF].copy(); d['t_rel']=np.log(d.execution_time_sec/d.device_short_id.map(r2)); d['t_log']=np.log(d.execution_time_sec)
pdv={}
for tgt in ['qubits','family']:
    pdv[f'unseen|{tgt}']=lodo(d,['t_log'],tgt,name='hgb')['perdev']
    pdv[f'calib|{tgt}']=lodo(d,['t_rel'],tgt,name='hgb')['perdev']
    acc={}
    for dev,g in b.groupby('device_short_id'):
        g=g.sort_values('ts').copy(); g['t_log']=np.log(g.execution_time_sec); g['p']=g.groupby('config').cumcount(); n=g.groupby('config')['p'].transform('max')
        tr,te=g[g.p<=n/2],g[g.p>n/2]; clf=model('hgb').fit(tr[['t_log']],tr[tgt]); acc[dev]=100*accuracy_score(te[tgt],clf.predict(te[['t_log']]))
    pdv[f'matched|{tgt}']=acc
    print(tgt,{k:round(np.mean(list(v.values())),1) for k,v in pdv.items() if tgt in k},flush=True)
out['perdev']=pdv
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'figdata.json'),'w'),default=float)
