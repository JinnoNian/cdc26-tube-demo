"""Explain static S2-only labels and the first closed divergence on each seed."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
from mechanics import NSET, csvout, physical_vertices, psf, tables


def query_changes(data,out):
    pop=np.load(data/"static_masks.npz")
    rows=[];gates=[];path_diffs=[]
    method=list(pop["methods"])
    table,_=tables("S1")
    for ni,n in enumerate(NSET):
        eps=psf.margins("proposed",n)
        for terminal in ("T0","T1"):
            s1,s2=[method.index(s+terminal) for s in ("S1","S2")]
            a,b=pop["packed"][ni,[s1,s2]]
            gain=np.unpackbits(b & ~a,axis=-1,bitorder="little",count=1001)
            state,idx=np.where(gain)
            rows.append(dict(N=n,terminal=terminal,changed_states=len(set(state)),gained_labels=len(state),
                             extra_fresh_states=int(((b.any(axis=1))&~(a.any(axis=1))).sum())))
            if not len(state): continue
            z=pop["states"][state].copy(); u=psf.U_GRID[idx]
            first=np.zeros(len(state),int)
            for k in range(1,n+1):
                z=psf.step(z,u)
                barrier=psf.h_of(z)
                failed=barrier<table[k,3]-psf.FTOL
                first[(first==0) & failed]=k
                vertices=np.array(physical_vertices(k),float)
                assert min(np.min(psf.h_of(z+v)) for v in vertices)>=-psf.FTOL-1e-12
                if k<n:
                    u,_=psf._tail_input(z,eps[k],psf.method_data("proposed"),psf.R_ZFP)
            assert np.all(first>0)
            for k in range(1,n+1):
                gates.append(dict(N=n,terminal=terminal,first_S1_barrier_rejection_age=k,
                                  S2_only_labels=int((first==k).sum())))
        # Align the two closed trajectories at their first DIFFERENT applied action.
        with np.load(data/f"steps_N{n}.npz") as logs:
            m=list(logs["methods"]); f=logs["f"]; seeds=logs["seeds"]
            f1,f2=f[m.index("S1T1")],f[m.index("S2T1")]
            for q,seed in enumerate(seeds):
                if np.isnan(f1[q,0,4]) or np.isnan(f2[q,0,4]):continue
                t=np.flatnonzero(f1[q,:,4]!=f2[q,:,4])
                if not len(t):continue
                k=t[0]
                assert np.array_equal(f1[q,k,:3],f2[q,k,:3])
                local1,local2=[abs(a[q,k,4]-a[q,k,2]) for a in (f1,f2)]
                whole1,whole2=[np.mean(abs(a[q,:,4]-a[q,:,2])) for a in (f1,f2)]
                path_diffs.append(dict(N=n,seed=int(seed),first_time=int(k),theta=f1[q,k,0],omega=f1[q,k,1],
                              common_desired=f1[q,k,2],S1_action=f1[q,k,4],S2_action=f2[q,k,4],
                              local_S2_minus_S1=local2-local1,episode_S2_minus_S1=whole2-whole1))
    csvout(out/"changed_states.csv",rows)
    csvout(out/"first_S1_gate.csv",gates)
    csvout(out/"first_action_divergence.csv",path_diffs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    query_changes(args.data,args.out)
