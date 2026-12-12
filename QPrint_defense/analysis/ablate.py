import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
b=load_l2()
SETS={
 'T: timing only':['execution_time_sec'],
 'T+E: + energy estimates':['execution_time_sec','cpu_energy_kwh','ram_energy_kwh','total_energy_kwh','watts_estimated'],
 'T+E+C: + CPU stats':['execution_time_sec','cpu_energy_kwh','ram_energy_kwh','total_energy_kwh','watts_estimated','cpu_usage_pct','cpu_clock_mhz','cpu_cores_used'],
 'All 11 minus memory':[f for f in L2_FEATS if f not in ('memory_footprint_mb','ram_usage_pct')],
 'All 11 (paper)':L2_FEATS,
}
res={}
for name,fs in SETS.items():
    for tgt in ['qubits','family']:
        for m in ['et','hgb']:
            t=time.time(); r=lodo(b,fs,tgt,name=m)
            mm=metrics(r['y'],r['p']); pdv=np.array(list(r['perdev'].values()))
            res[f'{name}|{tgt}|{m}']=dict(**mm,dev_std=pdv.std())
            print(f'{name:28s} {tgt:7s} {m:4s} acc={mm["acc"]:.1f} kappa={mm["kappa"]:.3f} devstd={pdv.std():.1f} ({time.time()-t:.0f}s)',flush=True)
json.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'ablate_l2.json'),'w'),indent=1)
