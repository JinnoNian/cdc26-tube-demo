"""Replay the forced-interruption logs against the saved nominal trajectories and indexed tubes."""
import argparse
import csv
import gzip
import json
import numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull
import compare as c


def polygon_rows(N):
    w=np.array([0.,c.psf.WBAR])
    verts=np.stack([w,-w])
    rows={1:np.array([[1.,0.,0.],[-1.,0.,0.],[0.,1.,-c.psf.WBAR],[0.,-1.,-c.psf.WBAR]])}
    for k in range(2,N+1):
        cloud=np.concatenate([verts@j.T+s*w for j in c.J for s in (-1,1)])
        hull=ConvexHull(cloud)
        verts=cloud[hull.vertices]
        rows[k]=hull.equations
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with gzip.open(args.data/'closed_loop.csv.gz','rt') as f:
        rows=[r for r in csv.DictReader(f) if float(r['dropout'])==1.]
    config=json.loads((args.data/'design.json').read_text())
    bank=np.array(config['metrics']); G=np.array(config['gamma']); N=10
    methods={m:(bank,c.propagate(bank,G,m=='cross')[1]) for m in ('cross','independent')}
    methods['original']=(bank[:1],c.propagate(bank[:1],G[:1,:1],False)[1])
    methods['retuned']=(bank[1:2],c.propagate(bank[1:2],G[1:2,1:2],False)[1])
    planes=polygon_rows(N)
    results=[]
    for method in c.PRIMARY:
        records=[r for r in rows if r['method']==method]
        peak_input_difference=0.; worst_slack=np.inf; worst_terminal_slack=np.inf
        tails=[]; terminal_steps=0; peak_anchor=0.; peak_dynamics=0.
        for r in records:
            t=int(r['t']); x=np.array([float(r['theta']),float(r['omega'])]); u=float(r['u_app'])
            if t==0:
                assert r['mode']=='fresh'
                plan=c.replay_plan(x,u,N)
            if 0<t<=N:
                err=x-plan['xs'][t]
                peak_anchor=max(peak_anchor,c.psf.nrm_M(err)[0]/c.psf.margins('proposed',N)[t])
                if method=='polygon':
                    eq=planes[t]
                    slack=-np.max(eq[:,:2]@err+eq[:,2])
                else:
                    metrics,radii=methods[method]
                    slack=np.min(radii[t]-np.sqrt(np.einsum('i,kij,j->k',err,metrics,err)))
                worst_slack=min(worst_slack,slack)
            if 0<t<N:
                assert r['mode']=='tail'
                ucheck=plan['us'][t]+c.psf.KF@(x-plan['xs'][t])
                tails.append(float(c.psf.nrm_M(x-plan['xs'][t])[0]))
            elif t>=N:
                assert r['mode']=='terminal'
                ucheck=c.psf.KF@x
                terminal_steps+=1
                worst_terminal_slack=min(worst_terminal_slack,c.psf.R_TERM-c.psf.nrm_M(x)[0])
            else:
                ucheck=u
            peak_input_difference=max(peak_input_difference,abs(u-ucheck))
            nxt=np.array([float(r['theta_next']),float(r['omega_next'])])
            peak_dynamics=max(peak_dynamics,np.max(abs(nxt-(c.psf.step(x,u)[0]+[0,float(r['w'])]))))
        assert worst_slack>=-1e-11 and worst_terminal_slack>0 and peak_input_difference<1e-11
        assert peak_anchor<=1+1e-11 and peak_dynamics<1e-11
        results.append(dict(method=method,seeds=len(set(r['seed'] for r in records)),tail_steps=len(tails),
                            terminal_steps=terminal_steps,nonzero_tail_errors=sum(v>1e-12 for v in tails),
                            maximum_measured_tail_error_M=max(tails),max_anchor_radius_fraction=peak_anchor,
                            min_mode_specific_error_slack=worst_slack,min_terminal_M_slack=worst_terminal_slack,
                            peak_replayed_input_abs_error=peak_input_difference,peak_dynamics_replay_error=peak_dynamics))
    c.write_csv(args.out,results)
    print(args.out)

if __name__=='__main__': main()
