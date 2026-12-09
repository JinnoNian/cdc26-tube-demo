"""Nested first-input grid refinement with unchanged plans, metrics and states."""
import argparse
import json
from pathlib import Path
import numpy as np
import compare as c


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    X=np.load(a.data/'paired_masks.npz')['state']
    m=np.array(json.loads((a.control/'fit.json').read_text())['metric'])
    tabs=c.build_tables()
    tabs['control_tuned_single']=c.propagate([m],np.array([[c.gamma(m,m)]]),False)[0]
    methods=('original','control_tuned_single','independent','cross','polygon')
    ncoarse=len(c.psf.U_GRID)
    fast={name:tabs[name] for name in methods}
    coarse=np.load(a.data/'paired_masks.npz')['packed']
    ctrl=np.load(a.control/'single_masks.npz')['packed']
    rows=[]
    old_grid=c.psf.U_GRID.copy()
    for step in (.02,.01,.005):
        c.psf.U_GRID=np.linspace(-c.psf.UMAX,c.psf.UMAX,1+round(2*c.psf.UMAX/step))
        accum={}
        stride=round(.02/step)
        for i in range(0,len(X),8):
            for N,masks in c.masks_batch(X[i:i+8],(2,10,20),fast):
                for method,mask in masks.items():
                    if method=='control_tuned_single':
                        raw=ctrl[c.HORIZONS.index(N),i:i+len(mask)]
                    else:
                        raw=coarse[c.HORIZONS.index(N),c.METHODS.index(method),i:i+len(mask)]
                    ref=np.unpackbits(raw,axis=1,count=ncoarse)
                    counts,widths,changed=accum.setdefault((N,method),([],[],[]))
                    counts.extend(np.any(mask,axis=1))
                    widths.extend((np.sum(mask,axis=1)-.5*mask[:,0]-.5*mask[:,-1])*step)
                    changed.append(int(np.sum(mask[:,::stride]!=ref)))
        for (N,method),(counts,widths,changed) in accum.items():
            rows.append(dict(N=N,method=method,grid_step=step,fresh=sum(counts),mean_trapezoid=np.mean(widths),
                             mismatches_on_shared_original_grid=sum(changed)))
    c.psf.U_GRID=old_grid
    c.write_csv(a.out,rows)
    print(a.out)

if __name__=='__main__': main()
