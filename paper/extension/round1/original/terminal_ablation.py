"""Original pendulum only: vary one terminal test, preserving every nominal candidate."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(PROJECT/'sim'))
import psf
import availability
import run_mc

HORIZONS=tuple(range(2,21))
CONTROL_HORIZONS=(2,4,6,10)


def terminal_fresh(n):
    return psf.R_TERM-psf.margins('proposed',n)[-1]


def write_csv(path,rows):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def grids(out):
    states=availability.sample_states()
    actions=psf.U_GRID
    eps=psf.margins('proposed',max(HORIZONS))
    fixed=psf.R_ZFP
    a,b,d=psf.M[0,0],psf.M[0,1],psf.M[1,1]
    cond=lambda t,o: np.sqrt(a*t*t + 2*b*t*o + d*o*o)
    shape=(len(HORIZONS),len(states),(len(actions)+7)//8)
    masks=[np.zeros(shape,dtype=np.uint8) for _ in range(2)]
    counts=np.zeros((2,len(HORIZONS),len(states)),dtype=np.int16)
    for start in range(0,len(states),20):
        j=slice(start,start+20)
        th,om=states[j,0,None],states[j,1,None]
        u=actions[None,:]
        tol=psf.FTOL
        ok=(abs(th)<=.5+tol)&(abs(om)<=2+tol)&(abs(u)<=10+tol)
        for i in range(1,max(HORIZONS)+1):
            th,om=th+.1*om,om+.1*(5*np.sin(th)+u)
            ok &= (1-(th/.5)**2-(om/2.)**2 >= psf.LH_M*eps[i]-tol)
            ok &= (abs(th)<=.5-psf.D_M[0]*eps[i]+tol)&(abs(om)<=2-psf.D_M[1]*eps[i]+tol)
            radius=cond(th,om)
            if i in HORIZONS:
                h=HORIZONS.index(i)
                for k,limit in enumerate((fixed,psf.R_TERM-eps[i])):
                    accepted=ok & (radius<=limit+tol)
                    masks[k][h,j]=np.packbits(accepted,axis=1,bitorder='little')
                    counts[k,h,j]=accepted.sum(axis=1)
            headroom=10-psf.G_M*eps[i]
            u=np.where(radius<=fixed,-15*th-11*om,-30*th-14*om)
            u=np.clip(u,-headroom,headroom)
    assert not np.any(np.bitwise_and(masks[0],np.bitwise_not(masks[1])))
    np.savez_compressed(out/'grid_masks.npz',fixed=masks[0],finite=masks[1],horizons=HORIZONS,states=states,actions=actions)
    native=json.loads((PROJECT/'sim'/'availability.json').read_text())['results']['proposed']
    rows=[]
    for j,h in enumerate(HORIZONS):
        row=dict(horizon=h,fixed_terminal_radius=fixed,finite_terminal_radius=terminal_fresh(h))
        for k,label in enumerate(('fixed','finite')):
            row[label+'_states']=int(np.count_nonzero(counts[k,j]))
            row[label+'_pairs']=int(counts[k,j].sum())
            row[label+'_width']=float(np.mean(counts[k,j]*psf.WIDTH_SCALE))
        row['gain_states']=row['finite_states']-row['fixed_states']
        row['gain_width']=row['finite_width']-row['fixed_width']
        assert row['fixed_states']==round(len(states)*native[str(h)]['availability'])
        assert abs(row['fixed_width']-native[str(h)]['width_mean'])<1e-10
        rows.append(row)
    write_csv(out/'grid_summary.csv',rows)


def rollouts(out, seed0, episodes, trace):
    # Only the terminal predicate changes. The saved and certified plans still use
    # the historical clipping schedule and original nominal switch radius.
    old_radius=psf.terminal_radius
    old_tail=psf._tail_input
    rows=[]
    comparison=[]
    raw=open_trace(out) if trace else None
    if trace:
        # Load the unmodified hierarchy and instrument exactly one non-branching
        # observation point immediately before application of the physical step.
        from types import ModuleType
        traced=ModuleType('archived_psf_trace')
        src=PROJECT/'sim'/'psf.py'
        traced.__file__=str(src)
        code=src.read_text()
        anchor='        x = step(x, u_app)[0] + np.array([0.0, ws[t]])'
        assert code.count(anchor)==1
        code=code.replace(anchor,'        record_step(name,N,seed,t,x,u_prop,u_app,ws[t],mode)\n'+anchor)
        exec(compile(code,str(src),'exec'),traced.__dict__)
        operator=traced
    else:
        operator=psf
    for n in CONTROL_HORIZONS:
        records={}
        for label in ('fixed','finite'):
            operator.terminal_radius=old_radius if label=='fixed' else lambda name,N: terminal_fresh(N)
            operator._tail_input=lambda X,e,m,r:old_tail(X,e,m,psf.R_ZFP)
            if trace:
                stream,writer=raw
                operator.record_step=lambda name,N,seed,t,x,proposal,u,w,mode: writer.writerow((label,N,seed,t,*x,proposal,u,w,mode))
            try:
                records[label]=[operator.rollout('proposed',n,seed0+i,T=150) for i in range(episodes)]
            finally:
                operator.terminal_radius=old_radius
                operator._tail_input=old_tail
            for k,rec in enumerate(records[label]):
                rows.append(dict(horizon=n,terminal_test=label,seed=seed0+k,**rec))
        common=[i for i,(x,y) in enumerate(zip(records['fixed'],records['finite'])) if not x['no_init'] and not y['no_init']]
        result=dict(horizon=n,paired_initial_certificates=len(common))
        for label,recs in records.items():
            result[label+'_initialized']=sum(1-r['no_init'] for r in recs)
            result[label+'_common_steps']=sum(recs[i]['steps'] for i in common)
            result[label+'_common_abs_intervention']=sum(recs[i]['interv_sum'] for i in common)/result[label+'_common_steps'] if common else None
            result[label+'_losses']=sum(r['loss'] for r in recs)
            result[label+'_safety_violations']=sum(r['viol'] for r in recs)
            result[label+'_input_violations']=sum(r['input_viol'] for r in recs)
            result[label+'_domain_violations']=sum(r['dom_viol'] for r in recs)
        comparison.append(result)
        print(result,flush=True)
    if raw is not None:
        raw[0].close()
    write_csv(out/'paired_native_seeds.csv',rows)
    write_csv(out/'control_summary.csv',comparison)


def open_trace(out):
    stream=gzip.open(out/'native_steps.csv.gz','wt',newline='',compresslevel=5)
    writer=csv.writer(stream)
    writer.writerow(('terminal_test','horizon','seed','step','theta','omega','desired_input','applied_input','disturbance_omega','mode'))
    return stream,writer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'terminal_ablation')
    parser.add_argument('--seed0',type=int,default=1000)
    parser.add_argument('--episodes',type=int,default=50)
    parser.add_argument('--control-only',action='store_true')
    parser.add_argument('--trace',action='store_true')
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    if not args.control_only:
        grids(out)
    rollouts(out,args.seed0,args.episodes,args.trace)

if __name__=='__main__':
    main()
