"""Independent continuous single-SPD tuning and paired fixed-design sensitivity."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.linalg import eigvalsh

import run
sys.path.insert(0, str(run.HERE.parent/"pendulum"))
import compare

METHODS = ["original", "grid_single", "refined_single", "independent", "cross",
           "window1", "window2", "window4", "polygon"]


def shape(parameters):
    loga, b = parameters
    a = np.exp(loga)
    return np.array([[a*a + b*b, b], [b, 1.]])


def single_table(metric):
    factor = compare.gamma(metric, metric)
    radii = np.r_[0., np.cumsum(factor**np.arange(compare.H))]
    return radii[:, None]*run.psf.WBAR*np.sqrt(metric[1,1])*compare.support_coeff(metric)


def tune():
    bank, G, _ = compare.design()
    baseline = bank[1]/bank[1][1,1]
    start = [np.log(np.sqrt(np.linalg.det(baseline))), baseline[0,1]]
    def objective(params):
        return compare.score(single_table(shape(params)))
    # Domain up to scale: bounded numerical search, no global optimality claim.
    bounds = [(np.log(.04), np.log(80.)), (-20., 28.)]
    candidates = []
    for seed in (107, 211, 347):
        result = differential_evolution(objective, bounds, seed=seed,
                                        maxiter=100, popsize=10, tol=1e-9, polish=False)
        candidates.append((f"DE-{seed}", result.x, result.nfev))
    candidates.append(("published-grid-start", start, 0))
    records=[]
    for label, x0, prior_nfev in candidates:
        result = minimize(objective, x0, bounds=bounds, method="Nelder-Mead",
                          options={"maxiter":1200,"xatol":1e-10,"fatol":1e-11})
        records.append(dict(start=label,initial=list(x0),params=list(result.x),
                            score=result.fun,evaluations=result.nfev+prior_nfev))
    best=min(records,key=lambda r:r["score"])
    m=shape(best["params"])
    return m,records


def psd_at_true_domain(target, source, factor):
    # c_lower is below cos(1/2) by the alternating series remainder.
    c_lower=sum((-1)**n*Q(1,2)**(2*n)/factorial(2*n) for n in range(6))
    qmat=lambda m: np.array([[Q(str(x)) for x in row] for row in m],dtype=object)
    t,s=qmat(target),qmat(source)
    out=[]
    for c in (c_lower,Q(1)):
        j = np.array([[Q(1),Q(1,10)], [c/2-Q(3,2),-Q(1,10)]],dtype=object)
        slack=Q(str(factor))**2*s-j.T@t@j
        d=slack[0,0]*slack[1,1]-slack[0,1]**2
        assert slack[0,0]>0 and d>0
        out.append({"c":str(c),"leading":str(slack[0,0]),"det":str(d)})
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    tables=compare.build_tables()
    m,records=tune()
    bank,G,_=compare.design()
    witnesses={"bank":{f"{i},{j}":psd_at_true_domain(r,s,G[i,j])
                      for i,r in enumerate(bank) for j,s in enumerate(bank)},
               "refined_single":psd_at_true_domain(m,m,compare.gamma(m,m))}
    tables["refined_single"]=single_table(m)
    tables["grid_single"]=tables["retuned"]
    for depth in (1,2,4):
        tables[f"window{depth}"]=run.suffix_table(depth,run.psf.WBAR)
    config={"metrics_score":{name:compare.score(tables[name]) for name in METHODS},
            "continuous_single_tuning":records,"matrix_refined":m.tolist(),
            "rho_refined":compare.gamma(m,m),
            "shape_search":"[[a²+b²,b],[b,1]], .04<=a<=80, -20<=b<=28",
            "code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__),Path(run.__file__),Path(compare.__file__))},
            "primary_mask_order":"little-endian bits, axes: state, amplitude, method, horizon, action byte"}
    (args.out/"design.json").write_text(json.dumps(config,indent=2)+"\n")
    (args.out/"rational_vertex_witnesses.json").write_text(json.dumps(witnesses,indent=2)+"\n")
    states=run.availability.sample_states()[:256]
    clip=run.psf.UMAX-run.psf.G_M*run.psf.margins("proposed",max(run.HORIZONS))
    # Freeze design once; scale the common physical W, without changing generated plans.
    all_tables=[w/run.psf.WBAR*tables[method] for w in run.AMPLITUDES for method in METHODS]
    shape_bits=(len(states),len(run.AMPLITUDES),len(METHODS),len(run.HORIZONS),-1)
    bits=np.stack([np.packbits(run.common_masks(x,all_tables,clip),axis=-1,bitorder="little")
                   for x in states]).reshape(shape_bits)
    masks=np.unpackbits(bits,axis=-1,count=len(run.psf.U_GRID),bitorder="little").astype(bool)
    assert (masks[:,0]==masks[:,0,:1]).all()
    for method in METHODS[:-1]:
        assert not (masks[:,:,METHODS.index(method)] & ~masks[:,:,METHODS.index("polygon")]).any()
    np.savez_compressed(args.out/"matched.npz",states=states,actions=run.psf.U_GRID,
                        methods=METHODS,amplitudes=run.AMPLITUDES,horizons=run.HORIZONS,bits=bits)
    cross=masks[:,:,METHODS.index("cross")]
    with (args.out/"matched.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["wmax","horizon","method","n","fresh","mean_width",
                     "certified_by_cross_only","certified_by_this_only"])
        for j,w in enumerate(run.AMPLITUDES):
            for hi,n in enumerate(run.HORIZONS):
                for mi,method in enumerate(METHODS):
                    selected=masks[:,j,mi,hi]
                    cm=cross[:,j,hi]
                    wr.writerow([w,n,method,len(states),selected.any(axis=1).sum(),
                                 selected.sum(axis=1).mean()*run.psf.WIDTH_SCALE,
                                 (cm & ~selected).sum(), (selected & ~cm).sum()])


if __name__=="__main__":
    main()
