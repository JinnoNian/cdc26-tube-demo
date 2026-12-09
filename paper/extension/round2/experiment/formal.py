"""Run the design frozen in preregistration.json on a fresh output directory."""
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import numpy as np
from mechanics import (BOOTSEED,CONTRASTS,EPISODES,EP_START,HERE,LENGTH,MAIN,METHODS,
                       NSET,PRIMARY_SEED,R1,ROOT,Engine,csvout,digest,exogenous,geometry_rows,
                       physical_vertices,psf,read,sample_states,tables)

FLOATS=("theta","omega","desired","proposed_unfiltered","applied","raw_applied","theta_next","omega_next",
        "center_theta","center_omega","nominal_input","h_next","input_slack","domain_slack")
INTS=("mode","age","birth","chosen_index","evaluated","skipped","fresh_failure")
MODES=("unused","fresh","tail","terminal","no_init","loss")
COMPARISONS=list(CONTRASTS)+[("S2T0","S1T0"),("S1T0","S0T0"),("S1T1","S1T0"),("S2T1","S2T0"),
                             ("IT1","AT1"),("XT1","IT1"),("S1T1","XT1"),("S2T1","AT1")]
REGFILES=["mechanics.py","kernel.cpp","regression.py","formal.py","historical_regression.json"]
R1INPUT=["pendulum/data/design.json","pendulum/control_data/fit.json","theory/hexagon.py",
         "theory/check_pendulum_bank.py","pendulum/compare.py"]


def registration():
    return {
        "study":"R2 confirmatory factorial; once generated, no design updates or repeated selection on the official data.",
        "frozen_utc":datetime.now(timezone.utc).isoformat(),
        "state_count":2000,"state_seed":PRIMARY_SEED,"state_law":"Original truncated radial elliptical annulus q~U(.1,.95), phi~U(0,2pi).",
        "episodes":EPISODES,"seeds":list(range(EP_START,EP_START+EPISODES)),
        "nonoverlap":"R1 original static 7, fit 71239, holdout 94127. R1 closed seeds 1000..1049,3000..3099,24000..24049. All R2 random seeds are disjoint.",
        "episode_law":"Original q~U(.2,.6), phase uniform; velocity perturbations U[-.01,.01], independent standard normal proposal noise, all shared across cells. Full 150 steps or no-init/loss.",
        "horizons":NSET,"length":LENGTH,"main":MAIN,"frozen_same_terminal_controls":["AT1","IT1","XT1"],
        "primary_contrasts":CONTRASTS,"all_reported_contrasts":COMPARISONS,
        "registered_statistics":"Physical-width estimator 20*n/1001 incl failed static starts; also trapezoid and exact counts. For each pair, mean of episode mean absolute applied-minus-desired on common initialized, complete runs. Count all initial failures, aborts and losses. Report complete and initialized separately. No zero imputation. Contrast=new minus old. Percentile paired bootstrap 20000 full-episode resamples, seed 863001 plus deterministic comparison/horizon index. Marginal 95% intervals, no multiplicity correction.",
        "decisions":"Keep new vertex test as an exact specialization for the relaxed set. Claim positive action evidence only on literal strict mask gains. For a given horizon claim resolved lower average intervention only when its registered paired 95% interval is strictly negative. Retain sign reversals/nulls and all initial losses. No tuning or resampling after looking at formal outcomes.",
        "integrity_gate":"Before running: all R1 masks in regression pass. Save any S0Tj⊄S1Tj, S1Tj⊄S2Tj, or SiT0⊄SiT1 label with state/action/identifiers; pause confirmatory interpretation if any. Floating tolerance 1e-9 old units, 1e-11 inherited S1/S2 physical-row inflation.",
        "search":"Grid of original 1,001 points; fixed historical nominal generator including switch to K and clipping on original infinite-terminal design. Static exhaustively tests all; closed-loop nearest-first search returns identical global nearest grid point, tie to smaller index.",
        "interruption":"Natural main batch has no artificial dropout. Separate diagnostic S2T1 N=10 first seed 862000; omit fresh solves at t=10..23 inclusive. If initialization fails retain raw record, additionally origin same exogenous signals. Age is t minus birth of last accepted fresh plan; age zero on replacement. Physical terminal Kx once inherited tail expires.",
        "timing":"Offline table rebuild after loading frozen physical model/design, record file-load & verified-rational reference construction separately from numerical geometry. Interleaved single-query native full-grid and nearest actions plus witness, and full per-step timing, measured on common pre-generated states, excluding compiler/disk; median/p95 and raw times.",
        "frozen_sha256":{x:digest(HERE/x) for x in REGFILES},
        "R1_sha256":{x:digest(R1/x) for x in R1INPUT},
        "original_sha256":{x:digest(ROOT/"sim"/x) for x in ("psf.py","constants.json","availability.py")},
        "historical_gate":read(HERE/"historical_regression.json")["full_grid_labels_checked"]}


def check_reg():
    a=read(HERE/"preregistration.json")
    for root,key in ((HERE,"frozen_sha256"),(R1,"R1_sha256"),(ROOT/"sim","original_sha256")):
        for name,d in a[key].items():
            if digest(root/name)!=d: raise ValueError(f"Changed registered input: {root/name}")


def static(en,out):
    states=sample_states(n=2000,seed=PRIMARY_SEED)
    history=np.load(R1/"pendulum/data/paired_masks.npz")["state"]
    holdout=sample_states(n=2000,seed=94127);fit=sample_states(n=192,seed=71239)
    reused=set(map(tuple,states)) & set(map(tuple,np.vstack([history,holdout,fit])))
    assert not reused
    bits=np.empty((len(NSET),len(METHODS),len(states),126),dtype=np.uint8)
    rows=[];inclusion=[];exceptions=[];differences=[]
    required=[("S0T0","S1T0"),("S1T0","S2T0"),("S0T1","S1T1"),("S1T1","S2T1"),
              ("S0T0","S0T1"),("S1T0","S1T1"),("S2T0","S2T1"),("IT1","XT1")]
    for hi,n in enumerate(NSET):
        for mi,m in enumerate(METHODS):
            bit=en.masks(states,m,n)
            bits[hi,mi]=bit
            b=np.unpackbits(bit,axis=-1,bitorder="little",count=1001)
            z=b.sum(axis=1)
            rows.append(dict(method=m,N=n,states=len(states),fresh=int((z>0).sum()),
                             pairs=int(z.sum()),width_mean=z.mean()*psf.WIDTH_SCALE,
                             width_trapezoid=psf.DU*(z-.5*b[:,0]-.5*b[:,-1]).mean()))
        for new,old in COMPARISONS:
            aa=bits[hi,METHODS.index(old)];bb=bits[hi,METHODS.index(new)]
            a=np.unpackbits(aa,axis=-1,bitorder="little",count=1001).astype(bool)
            b=np.unpackbits(bb,axis=-1,bitorder="little",count=1001).astype(bool)
            for relation,mask in (("gained",b & ~a),("lost",a & ~b)):
                where=np.argwhere(mask)
                if len(where):
                    i,j=where[0]
                    differences.append(dict(N=n,new=new,old=old,relation=relation,state_id=i,
                       theta=states[i,0],omega=states[i,1],grid_index=j,u0=psf.U_GRID[j],
                       full_population=int(len(where))))
            inclusion.append(dict(N=n,old=old,new=new,gained_pairs=int((b & ~a).sum()),
                                  lost_pairs=int((a & ~b).sum()),gained_fresh=int((b.any(axis=1)&~a.any(axis=1)).sum()),
                                  lost_fresh=int((a.any(axis=1)&~b.any(axis=1)).sum())))
        for old,new in required:
            oldmask=bits[hi,METHODS.index(old)];newmask=bits[hi,METHODS.index(new)]
            lost=np.unpackbits(oldmask & ~newmask,axis=-1,count=1001,bitorder="little")
            for i,j in np.argwhere(lost):
                exceptions.append(dict(N=n,old=old,new=new,state_id=int(i),grid_index=int(j),
                           theta=states[i,0],omega=states[i,1],u0=psf.U_GRID[j]))
    np.savez_compressed(out/"static_masks.npz",states=states,grid=psf.U_GRID,methods=METHODS,horizons=NSET,packed=bits)
    csvout(out/"static_summary.csv",rows);csvout(out/"inclusions.csv",inclusion)
    if differences: csvout(out/"static_witnesses.csv",differences)
    (out/"inclusion_exceptions.json").write_text(json.dumps(exceptions,indent=2)+'\n')
    if exceptions: raise ValueError("Registered inclusion discrepancy; saved exact witnesses")


def episode(engine,initial,winds,noises,method,n,skip=()):
    x=initial.copy()
    f=np.full((LENGTH,len(FLOATS)),np.nan)
    a=np.full((LENGTH,len(INTS)),-1,dtype=np.int16);a[:,0]=0
    wall=np.zeros(LENGTH,dtype=np.int64)
    plan=None;birth=-1
    for t in range(LENGTH):
        start=time.perf_counter_ns()
        prop=float(psf.KRL[0]*x[0]+psf.KRL[1]*x[1]+psf.SIGMA*noises[t])
        desired=min(psf.UMAX,max(-psf.UMAX,prop))
        skipped=t in skip
        if skipped: idx=-1;evaluated=0
        else: idx,fresh,evaluated=engine.solve(x,desired,method,n)
        fail=not skipped and idx<0
        if idx>=0:
            birth=t;plan=fresh
            mode=1;age=0
        elif plan is None:
            mode=4;age=-1
        else:
            age=t-birth
            if age<n: mode=2
            elif np.sqrt(x@psf.M@x)<=psf.R_TERM+psf.FTOL: mode=3
            else: mode=5
        a[t,:]=(mode,age,birth,idx,evaluated,int(skipped),int(fail))
        f[t,:4]=(*x,desired,prop)
        if mode in (4,5):
            wall[t]=time.perf_counter_ns()-start
            break
        if mode in (1,2):
            z=plan[age,:2];v=plan[age,2]
            raw=v+psf.KF[0]*(x[0]-z[0])+psf.KF[1]*(x[1]-z[1])
        else:
            z=np.full(2,np.nan);v=np.nan;raw=psf.KF[0]*x[0]+psf.KF[1]*x[1]
        u=float(np.clip(raw,-psf.UMAX,psf.UMAX)) if abs(raw)>psf.UMAX+psf.FTOL else raw
        wall[t]=time.perf_counter_ns()-start
        nxt=np.array([x[0]+psf.DT*x[1],x[1]+psf.DT*(psf.G*np.sin(x[0])+u)+winds[t]])
        h=1-4*nxt[0]**2-.25*nxt[1]**2
        f[t,4:]=(u,raw,*nxt,*z,v,h,psf.UMAX-abs(raw),
                 min(psf.THETA_MAX-abs(nxt[0]),psf.OMEGA_MAX-abs(nxt[1])))
        x=nxt
    return f,a,wall


def counts(method,n,seed,f,a):
    mode=a[:,0]
    run=(mode>=1)&(mode<=3)
    d=abs(f[run,4]-f[run,2])
    return dict(method=method,N=n,seed=seed,initialized=int(mode[0]!=4),steps=int(run.sum()),
                fresh=int((mode==1).sum()),tail=int((mode==2).sum()),terminal=int((mode==3).sum()),
                init_failed=int((mode==4).sum()),certificate_loss=int((mode==5).sum()),
                fresh_failure=int((a[:,6]==1).sum()),fresh_failure_after_init=int(((a[:,6]==1)&(mode!=4)).sum()),
                solver_skip=int((a[:,5]==1).sum()),safety_violations=int((f[run,11]<-psf.FTOL).sum()),
                input_violations=int((f[run,12]<-psf.FTOL).sum()),domain_violations=int((f[run,13]<-psf.FTOL).sum()),
                min_h=float(np.min(f[run,11])) if run.any() else np.nan,
                mean_intervention=float(np.mean(d)) if len(d)==LENGTH else np.nan)


def closed(engine,out):
    seeds=np.arange(EP_START,EP_START+EPISODES)
    signals=[exogenous(int(s)) for s in seeds]
    np.savez_compressed(out/"signals.npz",seed=seeds,initial=[p[0] for p in signals],
                       winds=[p[1] for p in signals],proposal_noise=[p[2] for p in signals])
    rows=[];summary=[];contrasts=[];counterexamples=[]
    for ni,n in enumerate(NSET):
        shape=(len(METHODS),len(seeds),LENGTH)
        floats=np.empty(shape+(len(FLOATS),));ints=np.empty(shape+(len(INTS),),dtype=np.int16)
        times=np.empty(shape,dtype=np.int64);group={}
        for j,m in enumerate(METHODS):
            rr=[]
            for i,seed in enumerate(seeds):
                f,a,t=episode(engine,*signals[i],m,n)
                floats[j,i]=f;ints[j,i]=a;times[j,i]=t
                rr.append(counts(m,n,int(seed),f,a))
            rows.extend(rr);group[m]=rr
            summ=dict(method=m,N=n,episodes=len(seeds),initialized=sum(z['initialized'] for z in rr),
                    completed=sum(z['steps']==LENGTH for z in rr),executed_steps=sum(z['steps'] for z in rr))
            keys=('fresh','tail','terminal','init_failed','certificate_loss','fresh_failure','fresh_failure_after_init',
                  'solver_skip','safety_violations','input_violations','domain_violations')
            summ.update({k:sum(z[k] for z in rr) for k in keys})
            executed=[z['mean_intervention'] for z in rr if z['steps']==LENGTH]
            summ["mean_intervention_initialized"]=np.mean(executed) if executed else np.nan
            summ["min_observed_h"]=min(z["min_h"] for z in rr if z["steps"])
            summary.append(summ)
        np.savez_compressed(out/f"steps_N{n}.npz",f=floats,a=ints,control_time_ns=times,
                           float_names=FLOATS,int_names=INTS,mode_names=MODES,methods=METHODS,seeds=seeds)
        for ci,(new,old) in enumerate(COMPARISONS):
            both=[];initial=0
            for x,y in zip(group[new],group[old]):
                initial+=int(x['initialized'] and y['initialized'])
                if x['steps']==LENGTH and y['steps']==LENGTH:
                    both.append((x['mean_intervention'],y['mean_intervention']))
                    if x['mean_intervention']>y['mean_intervention']+1e-12:
                        counterexamples.append(dict(N=n,new=new,old=old,seed=x['seed'],
                            intervention_new=x['mean_intervention'],intervention_old=y['mean_intervention']))
            val=np.array(both);diff=val[:,0]-val[:,1]
            rng=np.random.default_rng(BOOTSEED+100*ni+ci)
            ids=rng.integers(len(val),size=(20000,len(val)))
            lo,hi=np.quantile(diff[ids].mean(axis=1),[.025,.975])
            contrasts.append(dict(N=n,new=new,old=old,both_initialized=initial,n_paired=len(val),
                  mean_new=val[:,0].mean(),mean_old=val[:,1].mean(),difference=diff.mean(),lower95=lo,upper95=hi,
                  episodes_improve=int((diff<-1e-12).sum()),episodes_deteriorate=int((diff>1e-12).sum())))
        print("Completed horizon",n,flush=True)
    csvout(out/"episodes.csv",rows);csvout(out/"closed_summary.csv",summary);csvout(out/"contrasts.csv",contrasts)
    if counterexamples:csvout(out/"trajectory_order_counterexamples.csv",counterexamples)
    return signals


def stress(engine,out,signals):
    entries=[]
    signal=signals[0]
    for label in ("first_official_seed","origin_fallback_if_no_init"):
        if label!="first_official_seed": signal=(np.zeros(2),signal[1],signal[2])
        f,a,wall=episode(engine,*signal,"S2T1",10,skip=set(range(10,24)))
        for t,(ff,aa) in enumerate(zip(f,a)):
            if aa[0]==0: break
            row=dict(seed=EP_START,case=label,method="S2T1",N=10,t=t)
            row.update(zip(FLOATS,ff));row.update(zip(INTS,aa))
            row["mode"]=MODES[aa[0]];row["w"]=signal[1][t];row["noise"]=signal[2][t]
            entries.append(row)
        if a[0,0]!=4:break
    csvout(out/"stress.csv",entries)


def timing(engine,out):
    # Frozen parametric designs loaded only once by the applied controller.
    rows=[]
    for stage in ("S0","S1","S2","A","I","X"):
        for i in range(30):
            t=time.perf_counter_ns();tables(stage);dt=time.perf_counter_ns()-t
            rows.append(dict(scope="offline_build_with_load",method=stage,N=10,rep=i,query=-1,ns=dt))
    test_states=sample_states(n=128,seed=864001)
    targets=np.random.default_rng(864002).uniform(-10,10,size=len(test_states))
    for n in NSET:
        for i in range(2):
            for q,(x,desired) in enumerate(zip(test_states,targets)):
                for j in range(len(MAIN)):
                    m=MAIN[(q+i+j)%len(MAIN)]
                    t=time.perf_counter_ns()
                    idx,plan,num=engine.solve(x,desired,m,n)
                    dt=time.perf_counter_ns()-t
                    rows.append(dict(scope="fresh_ordered_witness",method=m,N=n,rep=i,query=q,ns=dt))
                    t=time.perf_counter_ns()
                    mask=np.unpackbits(engine.masks(x[None],m,n),count=len(psf.U_GRID),bitorder='little')
                    admiss=np.flatnonzero(mask);baseline=-1
                    if len(admiss):
                        baseline=int(admiss[np.argmin(abs(psf.U_GRID[admiss]-desired))])
                        psf.build_plan(x,psf.U_GRID[baseline],"proposed",n)
                    dt=time.perf_counter_ns()-t
                    assert baseline==idx
                    rows.append(dict(scope="exhaustive_grid_witness",method=m,N=n,rep=i,query=q,ns=dt))
    csvout(out/"timing_raw.csv",rows)
    summary=[]
    for scope,m,n in sorted({(d['scope'],d['method'],d['N']) for d in rows}):
        ns=np.array([d['ns'] for d in rows if (d['scope'],d['method'],d['N'])==(scope,m,n)])
        summary.append(dict(scope=scope,method=m,N=n,count=len(ns),p50_ms=np.median(ns)*1e-6,
                            p95_ms=np.quantile(ns,.95)*1e-6))
    csvout(out/"timing.csv",summary)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["register","run"])
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.mode=="register":
        result=read(HERE/"historical_regression.json")
        assert all(r["mismatched_pairs"]==0 for r in result["comparisons"])
        with (HERE/"preregistration.json").open('x') as f: json.dump(registration(),f,indent=2)
        return
    check_reg()
    out=args.out
    if out is None:raise SystemExit("Supply --out NEW_DIR")
    out.mkdir(parents=True,exist_ok=False)
    stamp={"started_utc":datetime.now(timezone.utc).isoformat(),"registration_sha256":digest(HERE/"preregistration.json"),
           "python":sys.version,"numpy":np.__version__,"platform":platform.platform(),
           "compiler":subprocess.check_output([os.environ.get("CXX","c++"),"--version"],text=True).splitlines()[0]}
    (out/"run.json").write_text(json.dumps(stamp,indent=2)+'\n')
    en=Engine();csvout(out/"geometry.csv",geometry_rows())
    static(en,out);print("Official static batch completed",flush=True)
    signals=closed(en,out);stress(en,out,signals);timing(en,out)
    stamp["finished_utc"]=datetime.now(timezone.utc).isoformat()
    (out/"run.json").write_text(json.dumps(stamp,indent=2)+'\n')


if __name__=="__main__": main()
