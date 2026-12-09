"""Independent fixed-state and paired, episode-level closed-loop check at N=10."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import time
import numpy as np
import compare_bank as cb

c=cb.compare
r=cb.run
METHODS=["original","independent","cross","window2","polygon"]


def write(rows, path):
    with (gzip.open(path,"wt",newline="") if path.suffix==".gz" else path.open("w",newline="")) as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    op=ap.parse_args().out
    op.mkdir(parents=True,exist_ok=False)
    tables=c.build_tables()
    tables["window2"]=r.suffix_table(2,r.psf.WBAR)
    tables={m:tables[m] for m in METHODS}
    xs=r.availability.sample_states(n=2000,seed=94127)
    states=[]
    for k in range(0,len(xs),8):
        _,mm=next(c.masks_batch(xs[k:k+8],[10],tables))
        for m,mask in mm.items():
            for i,count in enumerate(mask.sum(axis=1)):
                states.append(dict(id=k+i,theta=xs[k+i,0],omega=xs[k+i,1],method=m,
                                   count=int(count),width=float(count*r.psf.WIDTH_SCALE)))
    write(states,op/"fresh.csv.gz")
    ep=[]; raw=[]
    for seed in range(24000,24050):
        for m,table in tables.items():
            rows=c.closed_run(m,table,10,seed,0.,150)
            raw.extend(rows)
            ok=len(rows)==150 and all(x['mode'] in ('fresh','tail','terminal') for x in rows)
            ep.append(dict(seed=seed,method=m,complete=int(ok),steps=sum(np.isfinite(x['u_app']) for x in rows),
                           mean_abs_correction=np.mean([x['intervention'] for x in rows]) if ok else np.nan,
                           no_init=sum(x['mode']=='no_init' for x in rows),loss=sum(x['mode']=='loss' for x in rows),
                           fresh=sum(x['mode']=='fresh' for x in rows),tail=sum(x['mode']=='tail' for x in rows),
                           terminal=sum(x['mode']=='terminal' for x in rows),
                           observed_h_violations=sum(x['h_next'] < -r.psf.FTOL for x in rows),
                           observed_input_violations=sum(x['input_slack'] < -r.psf.FTOL for x in rows)))
    write(ep,op/"episodes.csv"); write(raw,op/"steps.csv.gz")
    summary={}
    by_method={m:[x for x in ep if x['method']==m] for m in METHODS}
    valid=np.array([all(by_method[m][i]['complete'] for m in METHODS) for i in range(50)])
    rng=np.random.default_rng(85561)
    indices=rng.integers(valid.sum(),size=(10000,valid.sum()))
    cross=np.array([x["mean_abs_correction"] for x in by_method["cross"]])[valid]
    for m in METHODS:
        means=np.array([x["mean_abs_correction"] for x in by_method[m]])[valid]
        delta=cross-means
        sta=[x for x in states if x["method"]==m]
        summary[m]=dict(available=sum(x["count"]>0 for x in sta),width=np.mean([x["width"] for x in sta]),
                        paired_episode_count=int(valid.sum()),mean_abs_correction=means.mean(),
                        cross_minus_method_mean=delta.mean(),
                        paired_bootstrap_95pct=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist())
    (op/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
