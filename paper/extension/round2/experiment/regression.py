"""Audit R2 against historical grids and independently evaluated six-point maxima."""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode=True
import numpy as np
from mechanics import Engine,R1,NSET,MAIN,METHODS,sample_states,psf,paired_vertices,physical_vertices


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists(): raise SystemExit("Choose a fresh output path")
    engine=Engine()
    bank=np.load(R1/"pendulum/data/paired_masks.npz")
    old=np.load(R1/"original/terminal_ablation/grid_masks.npz")
    single=np.load(R1/"pendulum/control_data/single_masks.npz")
    X=old["states"]
    report={"historical_state_seed":7,"historical_states":len(X),"grid":len(psf.U_GRID),"comparisons":[]}
    rng=np.random.default_rng(41921)
    z=X[rng.integers(len(X),size=400)]
    max_diff=0
    for k in range(max(NSET)+1):
        vv=np.array(physical_vertices(k),float)
        for p in z:
            brute=np.max((p[0]+vv[:,0])**2*4+(p[1]+vv[:,1])**2/4)
            coef=engine.tab["S2"][1][k]
            direct=4*p[0]**2+p[1]**2/4+np.max(coef[:,2]+abs(coef[:,:2]@p))
            max_diff=max(max_diff,abs(brute-direct))
    assert max_diff<1e-14
    report.update(max_quadratic_residual=max_diff,degenerate_vertex_counts=[len(physical_vertices(k)) for k in range(4)])
    pairs_compared=0
    for n in NSET:
        bi=list(bank["horizons"]).index(n);oi=list(old['horizons']).index(n)
        for method in METHODS:
            if method=='S0T0': ref=old["fixed"][oi]
            elif method=='S0T1': ref=old['finite'][oi]
            elif method=='S1T0':
                arc=bank['packed'][bi,list(bank['methods']).index('polygon')]
                ref=np.packbits(np.unpackbits(arc,axis=-1,count=1001),axis=-1,bitorder='little')
            else: ref=None
            # Frozen ablation stages on T0: change last radius only in this audit.
            if method in ('AT1','XT1','IT1'):
                if method=='AT1': arc=single['packed'][bi]
                else: arc=bank['packed'][bi,list(bank['methods']).index({'IT1':'independent','XT1':'cross'}[method])]
                ref=np.packbits(np.unpackbits(arc,axis=-1,count=1001),axis=-1,bitorder='little')
                engine.calls[method,n][6]=psf.R_ZFP
            got=engine.masks(X,method,n) if ref is not None else None
            if ref is not None:
                mismatch=np.unpackbits(got^ref,axis=-1,bitorder='little',count=1001)
                ids=np.argwhere(mismatch)
                report["comparisons"].append({"method":method if method not in ('AT1','XT1','IT1') else method.replace('T1','T0'),
                                               "N":n,"mismatched_pairs":len(ids),"first_differences":ids[:10].tolist()})
                if len(ids): print(report["comparisons"][-1],flush=True)
                pairs_compared+=len(X)*len(psf.U_GRID)
    engine=Engine()
    max_plan_error=0
    for n in NSET:
        for method in METHODS:
            for p,desired in zip(X[:8],rng.uniform(-10,10,8)):
                mask=np.unpackbits(engine.masks([p],method,n)[0],count=1001,bitorder='little').astype(bool)
                if mask.any():
                    ix=np.flatnonzero(mask);target=int(ix[np.argmin(abs(psf.U_GRID[ix]-desired))])
                else: target=-1
                got,plan,tried=engine.solve(p,desired,method,n)
                assert got==target,(method,n,got,target)
                if got>=0:
                    h=psf.build_plan(p,psf.U_GRID[got],"proposed",n)
                    diff=max(np.abs(h["us"]-plan[:n,2]).max(),np.abs(h["xs"]-plan[:,:2]).max())
                    max_plan_error=max(max_plan_error,diff)
    report.update(full_grid_labels_checked=pairs_compared,nearest_checks=len(METHODS)*len(NSET)*8,
                  max_rebuilt_plan_entry_difference=max_plan_error)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    assert max_plan_error<1e-12
    assert all(x["mismatched_pairs"]==0 for x in report["comparisons"])

if __name__=="__main__": main()
