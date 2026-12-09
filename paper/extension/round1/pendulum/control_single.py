"""Choose one metric by held-out certified action width, then evaluate frozen design."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import time
import numpy as np
import compare as c

FIT_SEED = 71239
FIT_N = 192
FIT_HORIZONS = (4, 10, 20)
FIT_INDICES = np.arange(0, len(c.psf.U_GRID), 10)
METHOD = "control_tuned_single"


def candidates():
    yield c.psf.M
    yield np.eye(2)
    for a in np.geomspace(.15,30.,33):
        for b in np.linspace(-3.,16.,39):
            yield np.array([[a*a+b*b,b],[b,1.]])


def fit():
    X=c.sample_states(n=FIT_N,seed=FIT_SEED)
    theta=np.broadcast_to(X[:,0,None],(len(X),len(FIT_INDICES))).copy()
    omega=np.broadcast_to(X[:,1,None],theta.shape).copy()
    u=c.psf.U_GRID[FIT_INDICES][None,:]+np.zeros_like(theta)
    residuals=[]
    terminals=[]
    for k in range(1, c.H+1):
        u_left=c.psf.UMAX-np.abs(u)
        theta,omega=theta+c.psf.DT*omega,omega+c.psf.DT*(c.psf.G*np.sin(theta)+u)
        nrm2=c.psf.M[0,0]*theta**2+2*c.psf.M[0,1]*theta*omega+c.psf.M[1,1]*omega**2
        b=1-(theta/c.psf.THETA_MAX)**2-(omega/c.psf.OMEGA_MAX)**2
        residuals.append((u_left,c.psf.THETA_MAX-np.abs(theta),c.psf.OMEGA_MAX-np.abs(omega),b))
        terminals.append(nrm2<=(c.psf.R_ZFP+c.psf.FTOL)**2)
        u=c.tail(theta,omega,nrm2,k,1.)
    scores=[]
    metrics=list(candidates())
    for m in metrics:
        tab,_=c.propagate([m],np.array([[c.gamma(m,m)]]),False)
        retain=np.ones(theta.shape,dtype=bool)
        counts=[]
        for i,res in enumerate(residuals):
            k=i+1
            for a,margin in zip(res,(tab[i,2],tab[k,0],tab[k,1],tab[k,3])):
                retain &= a>=margin-c.psf.FTOL
            if k in FIT_HORIZONS:
                counts.append(int(np.sum(retain & terminals[i])))
        scores.append(counts)
    idx=int(np.argmax(np.array(scores).sum(axis=1)))
    return metrics[idx],idx,scores


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--data',type=Path,required=True)
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--seeds',type=int,default=50)
    args.add_argument('--steps',type=int,default=150)
    args=args.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise SystemExit("Choose a new output folder.")
    started=time.perf_counter()
    m,idx,scores=fit()
    tab,_=c.propagate([m],np.array([[c.gamma(m,m)]]),False)
    cfg=dict(metric=m.tolist(),selected_id=idx,fit_seed=FIT_SEED,n_fit=FIT_N,fit_horizons=FIT_HORIZONS,
             fit_grid_indices=FIT_INDICES.tolist(),counts=scores,objective="max total certified grid candidates across 192 new states, three horizons, and 101 equispaced points of the original 1001-point grid; lowest ID breaks a tie",
             design_s=time.perf_counter()-started,seed0=1000,closed_loop_seeds=args.seeds,steps=args.steps)
    (out/'fit.json').write_text(json.dumps(cfg,indent=2)+'\n')
    base=np.load(args.data/'paired_masks.npz')
    X=base['state']; prop=base['proposal']; ref_methods=list(base['methods'])
    packed=np.zeros_like(base['packed'][:,0,:,:])
    summary=[]
    comparisons=[]
    rows=[]
    ngrid=len(c.psf.U_GRID)
    for i in range(0,len(X),8):
        for N,masks in c.masks_batch(X[i:i+8],c.HORIZONS,{METHOD:tab}):
            mask=masks[METHOD]
            packed[c.HORIZONS.index(N),i:i+len(mask)]=np.packbits(mask,axis=1)
    for hidx,N in enumerate(c.HORIZONS):
        mask=np.unpackbits(packed[hidx],axis=1,count=ngrid).astype(bool)
        def summarize(mask):
            count=mask.sum(axis=1)
            return (count,(count-.5*mask[:,0]-.5*mask[:,-1])*c.psf.DU,
                    np.min(np.where(mask,abs(c.psf.U_GRID[None,:]-prop[:,None]),np.inf),axis=1))
        count,width,distance=summarize(mask)
        fresh=count>0
        for i in range(len(X)):
            rows.append(dict(state_id=i,theta=X[i,0],omega=X[i,1],N=N,method=METHOD,count=count[i],
                             width_trapezoid=width[i],proposal=prop[i],projected_distance=distance[i]))
        summary.append(dict(N=N,method=METHOD,fresh=fresh.sum(),width_legacy=count.mean()*c.psf.WIDTH_SCALE,
                            width_trapezoid=width.mean(),mean_eligible_correction=distance[fresh].mean()))
        for m0 in c.PRIMARY:
            ref=np.unpackbits(base['packed'][hidx,ref_methods.index(m0)],axis=1,count=ngrid).astype(bool)
            cnt,wref,dref=summarize(ref)
            paired=(cnt>0)&fresh
            comparisons.append(dict(N=N,reference=m0,ctrl_only_pairs=int((mask&~ref).sum()),
                                    ref_only_pairs=int((ref&~mask).sum()),ctrl_only_states=int(np.sum(fresh&(cnt==0))),
                                    reference_only_states=int(np.sum((cnt>0)&~fresh)),common_eligible=int(paired.sum()),
                                    delta_ctrl_minus_reference_mean_width=float(np.mean(width-wref)),
                                    delta_ctrl_minus_reference_mean_paired_correction=float(np.mean(distance[paired]-dref[paired]))))
    np.savez_compressed(out/'single_masks.npz',packed=packed,methods=[METHOD],horizons=c.HORIZONS)
    c.write_csv(out/'first_action_summary.csv',summary)
    c.write_csv(out/'comparison.csv',comparisons)
    with gzip.open(out/'first_actions.csv.gz','wt',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]); wr.writeheader();wr.writerows(rows)
    tabs=c.build_tables()
    tabs[METHOD]=tab
    rows=[]
    for seed in range(1000,1000+args.seeds):
        for name in (*c.PRIMARY,METHOD):
            rows.extend(c.closed_run(name,tabs[name],10,seed,0.,args.steps))
    with gzip.open(out/'closed_loop.csv.gz','wt',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    metrics=[]
    for group in (*c.PRIMARY,METHOD):
        for seed in range(1000,1000+args.seeds):
            selected=[r for r in rows if r['method']==group and r['seed']==seed]
            valid=[r for r in selected if np.isfinite(r['u_app'])]
            metrics.append(dict(method=group,seed=seed,steps=len(valid),
                                mean_intervention=float(np.mean([r['intervention'] for r in valid])) if valid else np.nan,
                                fresh=sum(r["mode"]=="fresh" for r in selected),
                                tail=sum(r["mode"]=="tail" for r in selected),
                                terminal=sum(r["mode"]=="terminal" for r in selected),
                                no_init=sum(r['mode']=='no_init' for r in selected),loss=sum(r['mode']=='loss' for r in selected),
                                n_viol=sum(r['h_next'] < -c.psf.FTOL for r in valid),n_u_viol=sum(r['input_slack']< -c.psf.FTOL for r in valid)))
    c.write_csv(out/'paired_episode.csv',metrics)
    boot=np.random.default_rng(61328)
    ci=[]
    for m1,m0 in (('cross','original'),('cross','independent'),('cross','polygon'),('cross',METHOD)):
        v1={r['seed']:r['mean_intervention'] for r in metrics if r['method']==m1 and r['steps']==args.steps}
        v0={r['seed']:r['mean_intervention'] for r in metrics if r['method']==m0 and r['steps']==args.steps}
        seeds=sorted(v1.keys()&v0.keys())
        dif=np.array([v1[s]-v0[s] for s in seeds])
        choices=boot.choice(dif,(20000,len(dif)),replace=True)
        low,high=np.quantile(choices.mean(axis=1),[.025,.975])
        ci.append(dict(method=m1,reference=m0,n_paired=len(seeds),mean_method=np.mean([v1[s] for s in seeds]),
                       mean_reference=np.mean([v0[s] for s in seeds]),paired_difference=dif.mean(),lower95=low,upper95=high))
    c.write_csv(out/'intervention_ci.csv',ci)
    print("Completed",out)

if __name__=='__main__':
    main()
