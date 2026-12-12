import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
b=load_l2(); out={}
for refcfg in ['RY-RZ_1','RX-RY_1','DR_1']:
    rng=np.random.default_rng(0)
    # attacker's reference: a random half of the reference circuit's inferences on each device
    refrows=b[b.config==refcfg]; half=refrows.groupby('device_short_id').sample(frac=0.5,random_state=0)
    ref=half.groupby('device_short_id')['execution_time_sec'].median()
    d=b[b.config!=refcfg].copy()   # reference circuit removed from the evaluation entirely
    d['t_rel']=np.log(d['execution_time_sec']/d['device_short_id'].map(ref))
    for tgt in ['qubits','family']:
        r=lodo(d,['t_rel'],tgt,name='hgb'); mm=metrics(r['y'],r['p'])
        nc=d[tgt].nunique(); out[f'{refcfg}|{tgt}']=dict(**mm,n_classes=nc)
        print(refcfg,tgt,'acc=%.1f kappa=%.3f (classes %d, chance %.1f)'%(mm['acc'],mm['kappa'],nc,100/nc),flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'calib_robust.json'),'w'),indent=1,default=float)
