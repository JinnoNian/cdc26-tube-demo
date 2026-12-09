"""Compare independent full reruns and audit saved plans against the original NumPy plant."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
from scipy.spatial import ConvexHull
from mechanics import (HERE, R1, LENGTH, NSET, csvout, digest, physical_vertices, psf, tables)
from formal import FLOATS, INTS, MODES


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare_runs(data, replay):
    identical = []
    arrays = {}
    metadata = {}
    for source in sorted(data.iterdir()):
        target = replay / source.name
        if source.suffix == ".npz":
            with np.load(source) as a, np.load(target) as b:
                assert set(a.files) == set(b.files)
                names = [key for key in a.files if key != "control_time_ns"]
                for key in names:
                    x, y = a[key], b[key]
                    assert x.dtype == y.dtype and x.shape == y.shape
                    # This compares finite signs, zeros and the NaN payload bitwise.
                    assert x.tobytes() == y.tobytes(), (source.name, key)
                arrays[source.name] = names
        elif source.name == "run.json":
            a, b = (json.loads(p.read_text()) for p in (source, target))
            metadata = {key: a[key] for key in a if key not in ("started_utc", "finished_utc")}
            assert all(b[k] == v for k, v in metadata.items())
        elif source.name in ("timing.csv", "timing_raw.csv"):
            a, b = read_rows(source), read_rows(target)
            assert len(a) == len(b)
            assert all({k: v for k, v in x.items() if k not in ("ns","p50_ms","p95_ms")} ==
                       {k: v for k, v in y.items() if k not in ("ns","p50_ms","p95_ms")}
                       for x, y in zip(a, b))
        else:
            assert digest(source) == digest(target), source.name
            identical.append(source.name)
    return dict(byte_identical_files=identical, bit_identical_nonclock_arrays=arrays,
                timing_trial_design_identical=True, matching_metadata=metadata)


def maxerr(a, b):
    return float(np.max(np.abs(a-b), initial=0.))


def excess_membership(x, age):
    v = np.array(physical_vertices(age), float)
    if age == 0:
        return float(np.max(abs(x), initial=0.))
    if age == 1:
        return max(float(np.max(abs(x[:,0]), initial=0.)),
                   float(np.max(abs(x[:,1])-psf.WBAR, initial=0.)))
    # Normalized halfspace inequalities in physical coordinates.
    eq = ConvexHull(v).equations
    return float(np.max(x@eq[:,:2].T+eq[:,2],initial=0.))


def inspect(f, a, method, n, initial, winds, noises):
    """Vectorized by episode and action time, but each saved plan is propagated by age."""
    mode, age, birth, idx = a[:,:,:4].transpose(2,0,1)
    time_axis = np.arange(f.shape[1])[None,:]
    executed = (mode >= 1) & (mode <= 3)
    fresh = mode == 1
    tail = mode == 2
    term = mode == 3
    assert np.allclose(f[:,0,:2],initial,atol=0,rtol=0)
    assert np.all(age[fresh] == 0) and np.all(idx[fresh] >= 0)
    assert np.array_equal(birth[executed], (time_axis-age)[executed])
    assert ((age[tail]>0) & (age[tail]<n)).all() and (age[term]>=n).all()
    assert np.all(np.isnan(f[mode == 4,4])) and np.all(np.isnan(f[mode == 0]))
    nxt=f[:,:,6:8][executed]; x=f[:,:,:2][executed]; u=f[:,:,4][executed]
    physical=psf.step(x,u); physical[:,1]+=winds[executed]
    dynamics=maxerr(nxt,physical)
    desired=np.clip(x@psf.KRL + psf.SIGMA*noises[executed],-psf.UMAX,psf.UMAX)
    proposal=maxerr(desired, f[:,:,2][executed])
    continuity=maxerr(f[:,1:,:2][executed[:,1:]],f[:,:-1,6:8][executed[:,1:]])
    stage, tkind = method.split("T")
    tab,_=tables(stage)
    eps=psf.margins("proposed",n)
    md=psf.method_data("proposed")
    r=psf.R_ZFP if tkind=="0" else psf.R_TERM-eps[n]
    z=f[:,:,:2][fresh].copy(); v=psf.U_GRID[idx[fresh]].copy()
    cone=terminal_excess=plan_error=rows_excess=0.
    # Lookup ranks select the independently rebuilt nominal of each tail's original birth.
    where=np.where(fresh); rank=np.full(fresh.shape,-1)
    rank[where]=np.arange(len(z))
    for k in range(n+1):
        uses=tail & (age==k)
        if k<n:
            rows_excess=max(rows_excess,float(np.max(abs(v)+tab[k,2]-psf.UMAX,initial=0.)))
            if uses.any():
                ep,t=np.where(uses)
                ranks=rank[ep,birth[ep,t]]
                assert np.all(ranks>=0)
                plan_error=max(plan_error,maxerr(z[ranks],f[ep,t,8:10]),maxerr(v[ranks],f[ep,t,10]))
                cone=max(cone,excess_membership(f[ep,t,:2]-z[ranks],k))
                corrected=v[ranks]+(f[ep,t,:2]-z[ranks])@psf.KF
                plan_error=max(plan_error,maxerr(corrected,f[ep,t,5]))
        if k==0:
            plan_error=max(plan_error,maxerr(z,f[:,:,8:10][fresh]),maxerr(v,f[:,:,4][fresh]))
        if k>0:
            rows_excess=max(rows_excess,float(np.max(abs(z[:,0])+tab[k,0]-psf.THETA_MAX, initial=0.)),
                            float(np.max(abs(z[:,1])+tab[k,1]-psf.OMEGA_MAX, initial=0.)))
            if stage=="S2":
                for vertex in np.array(physical_vertices(k),float):
                    rows_excess=max(rows_excess,float(np.max(-psf.h_of(z+vertex),initial=0.)))
            else:
                rows_excess=max(rows_excess,float(np.max(tab[k,3]-psf.h_of(z),initial=0.)))
        if k==n:
            terminal_excess=float(np.max(psf.nrm_M(z)-r,initial=0.))
            first=term & (age==n)
            if first.any():
                ep,t=np.where(first)
                refs=rank[ep,birth[ep,t]]
                assert np.all(refs>=0)
                cone=max(cone,excess_membership(f[ep,t,:2]-z[refs],n))
            break
        z=psf.step(z,v)
        if k+1<n:
            v,_=psf._tail_input(z,eps[k+1],md,psf.R_ZFP)
    if term.any():
        xterm=f[:,:,:2][term]
        plan_error=max(plan_error,maxerr(xterm@psf.KF,f[:,:,5][term]))
        terminal_excess=max(terminal_excess,float(np.max(psf.nrm_M(xterm)-psf.R_TERM,initial=0.)))
    errors=dict(dynamics=dynamics, proposal=proposal,continuity=continuity,
                saved_plan_and_auxiliary_action=plan_error,certificate_age_set_excess=cone,
                candidate_stage_row_excess=rows_excess,anchor_terminal_excess=terminal_excess)
    assert max(errors.values())<=psf.FTOL+1e-12,errors
    return dict(method=method,N=n,episode_cells=len(f),applied_actions=int(executed.sum()),
                reconstructed_fresh_certificates=int(fresh.sum()),tail_actions=int(tail.sum()),
                terminal_actions=int(term.sum()),**errors)


def audit(data, replay, out):
    comparison=compare_runs(data,replay)
    sig=np.load(data/"signals.npz")
    audits=[]; timings=[]
    for n in NSET:
        with np.load(data/f"steps_N{n}.npz") as logs:
            floats,ints,clocks=logs["f"],logs["a"],logs["control_time_ns"]
            for j,m in enumerate(logs["methods"]):
                f,a=floats[j],ints[j]; ns=clocks[j]
                audits.append(inspect(f,a,str(m),n,sig["initial"],sig["winds"],sig["proposal_noise"]))
                for scope,mask in (("all_controller_invocations",a[:,:,0]!=0),("executed_control_steps",
                                    (a[:,:,0]>=1)&(a[:,:,0]<=3))):
                    x=ns[mask]
                    timings.append(dict(scope=scope,method=m,N=n,count=len(x),p50_ms=np.median(x)/1e6,
                                   p95_ms=np.quantile(x,.95)/1e6,mean_ms=x.mean()/1e6,total_s=x.sum()/1e9))
    stress=read_rows(data/"stress.csv")
    assert len(stress)==LENGTH
    fs=np.array([[float(q[k]) for k in FLOATS] for q in stress])[None,:,:]
    aa=np.array([[MODES.index(q[k]) if k=="mode" else int(q[k]) for k in INTS] for q in stress])[None,:,:]
    diag=inspect(fs,aa,"S2T1",10,sig["initial"][:1],sig["winds"][:1],sig["proposal_noise"][:1])
    timing_parts=[]
    # Record the three offline costs as separate operations. The actual hot controller
    # loads these cached tables at construction, and does no geometry work per action.
    for rep in range(30):
        start=time.perf_counter_ns()
        [json.loads(p.read_text()) for p in (R1/"pendulum/data/design.json",R1/"pendulum/control_data/fit.json")]
        readtime=time.perf_counter_ns()-start
        start=time.perf_counter_ns()
        v=[np.asarray(physical_vertices(k),float) for k in range(max(NSET)+1)]
        rationals=time.perf_counter_ns()-start
        start=time.perf_counter_ns()
        rows=np.array([[1.,0.],[0.,1.],psf.KF,[4.,1.],[4.,-1.]])
        for k,vertices in enumerate(v):
            p=vertices[(vertices[:,0]>0)|((vertices[:,0]==0)&(vertices[:,1]>=0))]
            h=np.max(np.abs(rows@p.T),axis=1)
            _=np.r_[h[:3],max(h[3:])]+(1e-11 if k else 0.)
            _=np.stack((8*p[:,0], .5*p[:,1], 4*p[:,0]**2+.25*p[:,1]**2),axis=1)
        coefficients=time.perf_counter_ns()-start
        timing_parts.extend(dict(scope=s,rep=rep,ns=t) for s,t in
                (("read_two_frozen_control_jsons",readtime),("exact_rational_reference_vertices",rationals),
                 ("float_coefficients_from_precomputed_vertices",coefficients)))
    csvout(out/"execution_audit.csv",audits); csvout(out/"controller_timing.csv",timings)
    csvout(out/"offline_timing_parts.csv",timing_parts)
    report={"second_full_run":comparison,"registered_natural_episodes_all_cells":sum(q["episode_cells"] for q in audits),
            "natural_applied_actions":sum(q["applied_actions"] for q in audits),
            "natural_reconstructed_fresh_certificates":sum(q["reconstructed_fresh_certificates"] for q in audits),
            "natural_tail_actions":sum(q["tail_actions"] for q in audits),
            "stress":diag,"maxima_by_check":{k:max(q[k] for q in [*audits,diag]) for k in
                ("dynamics","proposal","continuity","saved_plan_and_auxiliary_action","certificate_age_set_excess",
                 "candidate_stage_row_excess","anchor_terminal_excess")}}
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="second_full_run"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","replay","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    audit(args.data,args.replay,args.out)
