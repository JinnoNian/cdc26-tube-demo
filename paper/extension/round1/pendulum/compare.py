"""Matched-plan audit of the CDC 2026 discrete pendulum; see README.md."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
from functools import lru_cache

import numpy as np
import scipy
from scipy.linalg import eigvalsh
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
SIM = next(p / "sim" for p in HERE.parents if (p / "sim/psf.py").is_file())
sys.dont_write_bytecode = True
sys.path.insert(0, str(SIM))
import psf
from availability import sample_states

H = 20
HORIZONS = (2, 4, 6, 10, 15, 20)
J = np.array([[[1., psf.DT], [psf.DT * (psf.G*c + psf.KF[0]), 1+psf.DT*psf.KF[1]]]
              for c in (np.cos(psf.THETA_MAX), 1.)])
DIRECTIONS = np.array([[1., 0.], [0., 1.], psf.KF, [4., 1.], [4., -1.]])
NORMALIZERS = np.array([psf.THETA_MAX, psf.OMEGA_MAX, psf.UMAX, 1.])
METHODS = ("original", "original_exact_rate", "retuned", "independent", "cross", "polygon", "euclidean")
PRIMARY = ("original", "retuned", "independent", "cross", "polygon")


def support_coeff(metric):
    factors = np.sqrt(np.einsum("ij,jk,ik->i", DIRECTIONS, np.linalg.inv(metric), DIRECTIONS))
    return np.r_[factors[:3], max(factors[3:])]


def gamma(target, source):
    # Both endpoints suffice by convexity of the induced norm; outward offset for roundoff.
    return max(np.sqrt(eigvalsh(j.T @ target @ j, source)[-1]) for j in J) + 1e-9


def propagate(metrics, G, cross):
    coeff = np.array([support_coeff(m) for m in metrics])
    w = psf.WBAR * np.sqrt(np.array(metrics)[:, 1, 1])
    eps = np.zeros((H+1, len(metrics)))
    for k in range(H):
        eps[k+1] = w + (np.min(G * eps[k][None, :], axis=1) if cross else np.diag(G)*eps[k])
    return np.min(eps[:, :, None]*coeff, axis=1), eps


def mixed_G(metrics):
    G = np.array([[gamma(r,s) for s in metrics] for r in metrics])
    G[0, 0] = psf.RHO
    return G


def score(table):
    return float(np.sum(table[1:]/NORMALIZERS))


def polygon_table():
    # C_{k+1} = co(J_low C_k union J_high C_k) + W.
    # Convexification loses nonlinear state/slope correlation, while preserving every real error.
    w = np.array([0., psf.WBAR])
    vertices = np.zeros((1, 2))
    tabs = np.zeros((H+1,4))
    counts = [1]
    for k in range(1,H+1):
        if k == 1:
            vertices = np.stack([w,-w])
        else:
            cloud = np.concatenate([vertices @ j.T + sign*w for j in J for sign in (-1,1)])
            vertices = cloud[ConvexHull(cloud).vertices]
        h = np.max(vertices @ DIRECTIONS.T, axis=0)
        tabs[k] = np.r_[h[:3],max(h[3:])] + 1e-11
        counts.append(len(vertices))
    return tabs, counts


@lru_cache()
def design():
    start = time.perf_counter()
    # Every SPD metric up to scaling has this form for a>0. Finite search only.
    candidates = [psf.M, np.eye(2)]
    for a in np.geomspace(0.15, 30., 33):
        for b in np.linspace(-3., 16., 39):
            candidates.append(np.array([[a*a+b*b,b],[b,1.]]))
    single = []
    for m in candidates:
        tab,_ = propagate([m], np.array([[gamma(m,m)]]), False)
        single.append(score(tab))
    best = int(np.argmin(single))
    base = [psf.M,candidates[best]]
    cross_scores=[]
    for m in candidates:
        ms = base+[m]
        tab,_ = propagate(ms, mixed_G(ms), True)
        cross_scores.append(score(tab))
    chosen = int(np.argmin(cross_scores))
    bank = base+[candidates[chosen]]
    G = mixed_G(bank)
    minimum = min(float(np.linalg.eigvalsh(G[i,j]**2 * bank[j] - v.T@bank[i]@v)[0])
                  for i in range(3) for j in range(3) for v in J)
    assert minimum > 0
    details = dict(candidate_count=len(candidates), chosen_ids=[0,best,chosen],
                   metric_grid="a=geomspace(.15,30,33), b=linspace(-3,16,39), M=[[a²+b²,b],[b,1]], plus original and I",
                   objective="sum over k=1..20 of theta/.5 + omega/2 + input/10 + barrier/1, all nonnegative margins",
                   single_scores=single, triple_scores=cross_scores, metrics=[m.tolist() for m in bank],
                   gamma=G.tolist(), J=J.tolist(), min_vertex_psd_eigenvalue=minimum,
                   design_wall_s=time.perf_counter()-start)
    return bank, G, details


def build_tables(scale=1.0):
    """Index each returned array as [step, channel] for theta/omega/input/barrier."""
    bank, G, _ = design()
    original,_ = propagate([psf.M], np.array([[psf.RHO]]), False)
    refined,_ = propagate([psf.M], np.array([[gamma(psf.M,psf.M)]]), False)
    retuned,_ = propagate([bank[1]], G[1:2,1:2], False)
    independent,_ = propagate(bank, G, False)
    cross,_ = propagate(bank, G, True)
    poly,_ = polygon_table()
    euclidean,_ = propagate([np.eye(2)],np.array([[gamma(np.eye(2),np.eye(2))]]),False)
    assert np.max(cross-independent)<1e-12 and np.max(independent-retuned)<1e-12
    assert np.max(poly-cross)<5e-10
    return {key:scale*val for key,val in zip(METHODS,(original,refined,retuned,independent,cross,poly,euclidean))}


def tail(theta,omega,mnorm2,k,scale):
    inside = mnorm2 <= psf.R_ZFP**2
    gth=np.where(inside, psf.KF[0], psf.KPLAN[0])
    gom=np.where(inside, psf.KF[1], psf.KPLAN[1])
    ub=psf.UMAX-scale*CLIPS[k]
    return np.clip(gth*theta+gom*omega,-ub,ub)


CLIPS=psf.margins("proposed", H)*psf.G_M


def masks_batch(states, horizons, tables, scale=1.):
    # The shared nominal terminal set can be used unchanged for scales <=1.
    if not 0 <= scale <= 1:
        raise ValueError("Fixed original terminal anchor is verified here only for scales 0..1")
    horizons = set(horizons)
    theta=states[:,0,None]+np.zeros((1,psf.U_GRID.size))
    omega=states[:,1,None]+np.zeros((1,psf.U_GRID.size))
    u=np.broadcast_to(psf.U_GRID,theta.shape)
    ftol=psf.FTOL
    valid=(np.abs(theta)<=psf.THETA_MAX+ftol)&(np.abs(omega)<=psf.OMEGA_MAX+ftol)
    valid &= psf.h_of(states)[:,None]>=-ftol
    running={method:valid.copy() for method in tables}
    for i in range(max(horizons)):
        k=i+1
        theta,omega=(theta+psf.DT*omega,omega+psf.DT*(psf.G*np.sin(theta)+u))
        h=1-(theta/psf.THETA_MAX)**2-(omega/psf.OMEGA_MAX)**2
        nrm2=psf.M[0,0]*theta**2+2*psf.M[0,1]*theta*omega+psf.M[1,1]*omega**2
        abs_th,abs_om,abs_u=np.abs(theta),np.abs(omega),np.abs(u)
        terminal = nrm2 <= (psf.R_ZFP+ftol)**2
        for m,tab in tables.items():
            running[m] &= ((abs_u<=psf.UMAX-tab[i,2]+ftol)
                           &(abs_th<=psf.THETA_MAX-tab[k,0]+ftol)
                           &(abs_om<=psf.OMEGA_MAX-tab[k,1]+ftol)
                           &(h>=tab[k,3]-ftol))
        if k in horizons:
            yield k,{m:mask & terminal for m,mask in running.items()}
        u=tail(theta,omega,nrm2,k,scale)


def certify_shared(x, horizons, tables, scale=1.):
    return {n:{m:b[0] for m,b in masks.items()}
            for n,masks in masks_batch(np.asarray(x)[None,:],horizons,tables,scale)}


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def replay_plan(x,u0,N):
    # Historical table, switching and clipping, irrespective of the accepting certificate.
    return psf.build_plan(x,u0,"proposed",N)


def closed_run(method, table, horizon, seed, dropout, T):
    rng=np.random.default_rng(seed)
    q=rng.uniform(.2,.6)
    phi=rng.uniform(0,2*np.pi)
    x=q*np.array([psf.THETA_MAX*np.cos(phi),psf.OMEGA_MAX*np.sin(phi)])
    winds=rng.uniform(-psf.WBAR,psf.WBAR,size=T)
    noises=rng.standard_normal(T)
    dropped=rng.random(T)<dropout
    plan=None
    pos=0
    rows=[]
    for t in range(T):
        proposal=float(np.clip(psf.KRL@x+psf.SIGMA*noises[t],-psf.UMAX,psf.UMAX))
        skip=t>0 and dropped[t]
        started=time.perf_counter_ns()
        if skip:
            choices=np.array([])
        else:
            mask=certify_shared(x,[horizon],{method:table})[horizon][method]
            choices=psf.U_GRID[mask]
        ns=time.perf_counter_ns()-started
        if len(choices):
            u=float(choices[np.argmin(abs(choices-proposal))])
            plan=replay_plan(x,u,horizon)
            pos=0
            mode="fresh"
        elif plan is None:
            mode="no_init"
            u=np.nan
        else:
            pos+=1
            if pos<horizon:
                u=plan['us'][pos]+psf.KF@(x-plan['xs'][pos])
                mode="tail"
            elif psf.nrm_M(x)[0]<=psf.R_TERM+psf.FTOL:
                u=psf.KF@x
                mode="terminal"
            else:
                u=np.nan
                mode="loss"
        nxt=psf.step(x,u)[0]+[0.,winds[t]] if np.isfinite(u) else np.array([np.nan,np.nan])
        rows.append(dict(method=method,N=horizon,seed=seed,dropout=dropout,t=t,
                         theta=x[0],omega=x[1],w=winds[t],proposal_noise=noises[t],skipped=int(skip),
                         u_nom=proposal,u_app=u,intervention=abs(u-proposal),mode=mode,
                         candidate_count=len(choices) if not skip else -1,certify_ns=ns if not skip else -1,
                         theta_next=nxt[0],omega_next=nxt[1],
                         h_next=float(psf.h_of(nxt)[0]),input_slack=psf.UMAX-abs(u)))
        if not np.isfinite(u): break
        x=nxt
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--states",type=int,default=2000)
    parser.add_argument("--seeds",type=int,default=12)
    parser.add_argument("--steps",type=int,default=60)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("Choose a new/empty output folder to preserve all completed evidence.")
    tabs=build_tables()
    bank,G,details=design()
    poly_start=time.perf_counter()
    _,poly_counts=polygon_table()
    details.update(polygon_vertices=poly_counts,polygon_precompute_s=time.perf_counter()-poly_start)
    details.update(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                   platform=platform.platform(),horizons=HORIZONS,state_count=args.states,
                   state_seed=7,seed0=1000,n_seeds=args.seeds,steps=args.steps,decision_tolerance=psf.FTOL,
                   psf_source=str(SIM.name)+"/psf.py",R_ZFP=psf.R_ZFP,R_terminal=psf.R_TERM,
                   M_anchor=psf.M.tolist(),rho_anchor=psf.RHO,K_f=psf.KF.tolist(),
                   K_plan=psf.KPLAN.tolist(),dt=psf.DT,g=psf.G,W_velocity=psf.WBAR)
    (out/"design.json").write_text(json.dumps(details,indent=2)+"\n")
    margin_rows=[dict(method=m,k=k,theta=row[0],omega=row[1],input=row[2],barrier=row[3])
                 for m,tab in tabs.items() for k,row in enumerate(tab)]
    write_csv(out/"margins.csv",margin_rows)
    X=sample_states()[:args.states]
    assert len(X)==args.states
    # One paired nominal proposal per state, generated independently of design and state sample.
    rng=np.random.default_rng(8128)
    proposal=np.clip(X@psf.KRL+psf.SIGMA*rng.standard_normal(len(X)),-psf.UMAX,psf.UMAX)
    rows=[]
    packed=np.zeros((len(HORIZONS),len(METHODS),len(X),(len(psf.U_GRID)+7)//8),dtype=np.uint8)
    for idx in range(0,len(X),8):
        states=X[idx:idx+8]
        for N,masks in masks_batch(states,HORIZONS,tabs):
            for first,second in (("original","independent"),("retuned","independent"),
                                  ("independent","cross"),("cross","polygon")):
                if np.any(masks[first]&~masks[second]):
                    raise AssertionError((idx,N,first,second))
            for m,mask in masks.items():
                packed[HORIZONS.index(N),METHODS.index(m),idx:idx+len(states)]=np.packbits(mask,axis=1)
                count=mask.sum(axis=1)
                width_trap=(count-.5*mask[:,0]-.5*mask[:,-1])*psf.DU
                for j in range(len(states)):
                    i=idx+j
                    valid=psf.U_GRID[mask[j]]
                    nearest=(float(valid[np.argmin(abs(valid-proposal[i]))]) if len(valid) else np.nan)
                    rows.append(dict(state_id=i,theta=X[i,0],omega=X[i,1],N=N,method=m,
                                     count=count[j],width_legacy=count[j]*psf.WIDTH_SCALE,
                                     width_trapezoid=width_trap[j],mode="fresh" if len(valid) else "empty_grid",
                                     proposal=proposal[i],u_nearest=nearest,abs_correction=abs(nearest-proposal[i])))
    np.savez_compressed(out/"paired_masks.npz",packed=packed,state=X,u_grid=psf.U_GRID,
                        horizons=HORIZONS,methods=METHODS,proposal=proposal)
    # Per-state CSV is generated from deterministic data; bit-packed candidates preserve holes.
    import gzip
    with gzip.open(out/"first_actions.csv.gz","wt",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=rows[0])
        wr.writeheader(); wr.writerows(rows)
    summary=[]
    for N in HORIZONS:
        for m in METHODS:
            selected=[r for r in rows if r["N"]==N and r["method"]==m]
            feasible=[r for r in selected if r["count"]>0]
            summary.append(dict(N=N,method=m,states=len(selected),fresh=len(feasible),
                                width_legacy=np.mean([r["width_legacy"] for r in selected]),
                                width_trapezoid=np.mean([r["width_trapezoid"] for r in selected]),
                                eligible_mean_correction=np.mean([r["abs_correction"] for r in feasible]) if feasible else np.nan))
    write_csv(out/"first_action_summary.csv",summary)
    rolled=[]
    for N,drop in ((4,0.),(10,0.),(20,0.),(10,1.)):
        for seed in range(1000,1000+args.seeds):
            for m in PRIMARY:
                rolled.extend(closed_run(m,tabs[m],N,seed,drop,args.steps))
    with gzip.open(out/"closed_loop.csv.gz","wt",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=rolled[0]); wr.writeheader(); wr.writerows(rolled)
    summary=[]
    for N,drop in ((4,0.),(10,0.),(20,0.),(10,1.)):
        eligible=set(range(1000,1000+args.seeds))
        for row in rolled:
            if row["N"]==N and row["dropout"]==drop and row["mode"] in ("no_init","loss"):
                eligible.discard(row["seed"])
        for m in PRIMARY:
            selected=[r for r in rolled if r["N"]==N and r["method"]==m and r["dropout"]==drop]
            paired=[r for r in selected if r["seed"] in eligible]
            timed=[r['certify_ns']*1e-6 for r in paired if r['certify_ns']>=0]
            summ=dict(N=N,dropout=drop,method=m,paired_complete_seeds=len(eligible),paired_steps=len(paired),
                      paired_mean_intervention=np.mean([r['intervention'] for r in paired]) if paired else np.nan,
                      p50_certify_ms=np.median(timed) if timed else np.nan,
                      p95_certify_ms=np.quantile(timed,.95) if timed else np.nan,
                      min_next_h=min(r['h_next'] for r in paired) if paired else np.nan)
            for mode in ("fresh","tail","terminal","no_init","loss"):
                summ[mode]=sum(r["mode"]==mode for r in selected)
            summ["observed_h_violations"]=sum(r["h_next"] < -psf.FTOL for r in selected)
            summ["observed_input_violations"]=sum(r["input_slack"] < -psf.FTOL for r in selected)
            summary.append(summ)
    write_csv(out/"closed_summary.csv",summary)
    print("Completed",out,flush=True)


if __name__=="__main__":
    main()
