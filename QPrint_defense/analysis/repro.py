import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
b=load_l2()
res={}
for tgt in ['qubits','family']:
    for m in ['rf','et','hgb']:
        t=time.time(); r=lodo(b,L2_FEATS,tgt,name=m)
        mm=metrics(r['y'],r['p']); pd_=np.array(list(r['perdev'].values()))
        res[f'{tgt}/{m}']=dict(**mm, dev_mean=pd_.mean(), dev_std=pd_.std(), dev_min=pd_.min(), dev_max=pd_.max())
        print(tgt,m,{k:round(v,3) for k,v in res[f'{tgt}/{m}'].items()}, f'{time.time()-t:.0f}s', flush=True)
json.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'repro_l2.json'),'w'),indent=1)
