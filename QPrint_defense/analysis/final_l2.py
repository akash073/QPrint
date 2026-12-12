import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.metrics import mutual_info_score, confusion_matrix
b=load_l2(); REF='DR_1'
half=b[b.config==REF].groupby('device_short_id').sample(frac=0.5,random_state=0)
ref=half.groupby('device_short_id')['execution_time_sec'].median()
d=b[b.config!=REF].copy(); d['t_rel']=np.log(d['execution_time_sec']/d['device_short_id'].map(ref))
out={}
def bits(y,p):
    return mutual_info_score(y,p)/np.log(2)
for tgt in ['qubits','family','config']:
    r=lodo(d,['t_rel'],tgt,name='hgb',proba=True); y=r['y']; P=r['P']; cls=r['classes']
    mm=metrics(y,r['p']); top3=100*np.mean([yy in cls[np.argsort(-pp)[:3]] for yy,pp in zip(y,P)])
    H=np.log2(len(cls)); I=bits(y,r['p'])
    rng=np.random.default_rng(0)
    grp=pd.Series(range(len(y))).groupby([d.loc[r['idx'],'device_short_id'].values,d.loc[r['idx'],'config'].values]).indices
    agg={}
    for k in [1,5,10,25,50]:
        c=t=0; yt=[];pt=[]
        for ids in grp.values():
            ids=rng.permutation(ids); n=(len(ids)//k)*k
            if n==0: continue
            ch=ids[:n].reshape(-1,k); pr=cls[P[ch].mean(1).argmax(1)]
            c+=(pr==y[ch[:,0]]).sum(); t+=len(ch); yt+=list(y[ch[:,0]]); pt+=list(pr)
        agg[k]=dict(acc=100*c/t,bits=bits(np.array(yt),np.array(pt)))
    out[tgt]=dict(**mm,top3=top3,H=H,bits=I,n_classes=len(cls),agg=agg)
    print(tgt,'n=%d acc=%.1f kappa=%.3f top3=%.1f MI=%.2f/%.2f bits'%(len(cls),mm['acc'],mm['kappa'],top3,I,H),
          {k:(round(v['acc'],1),round(v['bits'],2)) for k,v in agg.items()},flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'final_l2.json'),'w'),indent=1,default=float)
