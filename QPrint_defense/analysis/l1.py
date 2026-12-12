import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
a=load_l1()
SETS={'T: timing only':['execution_time_sec'],
      'T+C: + CPU stats':['execution_time_sec','cpu_usage_pct','cpu_clock_mhz','cpu_cores_used'],
      'T+C+E: + energy':['execution_time_sec','cpu_usage_pct','cpu_clock_mhz','cpu_cores_used','cpu_energy_kwh','ram_energy_kwh','total_energy_kwh'],
      'All 10 minus memory':[f for f in L1_FEATS if f not in ('memory_footprint_mb','ram_usage_pct')],
      'All 10 (paper)':L1_FEATS}
out={}
for name,fs in SETS.items():
    t=time.time(); r=lodo(a,fs,'quantum',name='hgb',max_train=40000)
    y,p=r['y'],r['p']; mm=metrics(y,p); pdv=np.array(list(r['perdev'].values()))
    tpr=100*((p==1)&(y==1)).sum()/(y==1).sum(); fpr=100*((p==1)&(y==0)).sum()/(y==0).sum()
    ds=a.loc[r['idx'],'dataset'].values
    perds={d:100*accuracy_score(y[ds==d],p[ds==d]) for d in np.unique(ds)}
    out[name]=dict(**mm,tpr=tpr,fpr=fpr,dev_mean=pdv.mean(),dev_std=pdv.std(),dev_min=pdv.min(),dev_max=pdv.max(),perds=perds)
    print(f'{name:22s} acc={mm["acc"]:.1f} k={mm["kappa"]:.3f} TPR={tpr:.1f} FPR={fpr:.1f} dev={pdv.mean():.1f}±{pdv.std():.1f} [{pdv.min():.1f},{pdv.max():.1f}] perds={ {k:round(v,1) for k,v in perds.items()} } ({time.time()-t:.0f}s)',flush=True)
# transfer with drift-robust features (T+C), device held out as well
FS=SETS['T+C: + CPU stats']
def xfer(train_mask, test_mask):
    accs=[]; ys=[]; ps=[]
    for d in sorted(a.device_short_id.unique()):
        tr=a[train_mask & (a.device_short_id!=d)]; te=a[test_mask & (a.device_short_id==d)]
        tr=tr.sample(min(len(tr),40000),random_state=0)
        clf=model('hgb').fit(tr[FS],tr['quantum']); pr=clf.predict(te[FS]); ys.append(te.quantum.values); ps.append(pr)
    return 100*accuracy_score(np.concatenate(ys),np.concatenate(ps))
X={}
for d1 in ['MNIST','FashionMNIST','CIFAR10']:
    for d2 in ['MNIST','FashionMNIST','CIFAR10']:
        X[f'{d1}->{d2}']=xfer(a.dataset==d1, a.dataset==d2)
print('dataset transfer',{k:round(v,1) for k,v in X.items()},flush=True)
cnn=a.model_type.isin(['CNN','QuantumCNN4']); yolo=a.model_type.isin(['YOLO26n-CLS','HybridQuantumYOLO26n_5q'])
M={'CNN pair->YOLO pair':xfer(cnn,yolo),'YOLO pair->CNN pair':xfer(yolo,cnn)}
print('model transfer',{k:round(v,1) for k,v in M.items()},flush=True)
out['dataset_transfer']=X; out['model_transfer']=M
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'l1.json'),'w'),indent=1,default=float)
