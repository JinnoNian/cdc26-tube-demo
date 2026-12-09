"""Warm sequential online calls on common state/proposal pairs; excludes training and I/O."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import compare as c


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    tabs=c.build_tables();metrics,G,config=c.design()
    ctrl=np.array(json.loads((args.control/'fit.json').read_text())['metric'])
    ctrl_G=np.array([[c.gamma(ctrl,ctrl)]])
    def ctrl_table():
        return c.propagate([ctrl],ctrl_G,False)[0]
    tabs['control_tuned_single']=ctrl_table()
    makers={'original':lambda:c.propagate([c.psf.M],np.array([[c.psf.RHO]]),False),
            'control_tuned_single':ctrl_table,'independent':lambda:c.propagate(metrics,G,False),
            'cross':lambda:c.propagate(metrics,G,True),'polygon':c.polygon_table}
    records=[]
    methods=list(makers)
    raw=np.load(args.data/'paired_masks.npz')
    X=raw['state'];proposals=raw['proposal']
    rng=np.random.default_rng(6747)
    states=rng.choice(len(X),size=128,replace=False)
    def apply(m,idx,n):
        mask=c.certify_shared(X[idx],[n],{m:tabs[m]})[n][m]
        valid=c.psf.U_GRID[mask]
        if len(valid):
            action=valid[np.argmin(abs(valid-proposals[idx]))]
            c.replay_plan(X[idx],action,n)
        return len(valid)
    for method in methods:
        makers[method]()
        apply(method,states[0],10)
    for repeat in range(60):
        for m in rng.permutation(methods):
            start=time.perf_counter_ns(); makers[m](); elapsed=time.perf_counter_ns()-start
            records.append(dict(work='offline_table',method=m,N=c.H,repeat=repeat,state_id=-1,certified=-1,wall_ns=elapsed))
    for n in (4,10,20):
        for repeat in range(3):
            for idx in rng.permutation(states):
                for m in rng.permutation(methods):
                    start=time.perf_counter_ns();count=apply(m,idx,n);elapsed=time.perf_counter_ns()-start
                    records.append(dict(work='fresh_filter',method=m,N=n,repeat=repeat,
                                        state_id=idx,certified=count,wall_ns=elapsed))
    args.out.mkdir(exist_ok=True,parents=True)
    c.write_csv(args.out/'timing_raw.csv',records)
    agg=[]
    for work,n in [('offline_table',20)]+[('fresh_filter',n) for n in (4,10,20)]:
        for m in methods:
            items=np.array([r['wall_ns'] for r in records if r['work']==work and r['N']==n and r['method']==m])*1e-6
            agg.append(dict(work=work,N=n,method=m,observations=len(items),p50_ms=np.median(items),p95_ms=np.quantile(items,.95)))
    c.write_csv(args.out/'timing_summary.csv',agg)
    print(args.out)

if __name__=='__main__': main()
