"""Rebuild selected masks from the two physical Jacobians, independently of R2 tables/kernel."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CON = json.loads((ROOT / "sim/constants.json").read_text())
M = np.array(CON["M"])
MI = np.linalg.inv(M)
KF = np.array([-15., -11.])
NORMALS = np.array([[1.,0.], [0.,1.], KF, [4.,1.], [4.,-1.]])
GRID = np.arange(-10.,10.01,.02)
IDS = [0,1,7,31,127,255,511,1023,1499,1999]
EPS = np.zeros(11)
for k in range(10):
    EPS[k+1] = CON["rho"]*EPS[k]+CON["wbar_M"]
DUALS = np.sqrt(((NORMALS @ MI) * NORMALS).sum(axis=1))
W = np.array([0.,.01])

def make_hulls():
    hulls = [np.zeros((1,2))]
    for k in range(10):
        old = hulls[-1]
        cloud = np.unique(np.concatenate([
            old @ np.array([[1.,.1],[.1*(5.*c-15.),-.1]]).T + s*W
            for c in [np.cos(.5),1.] for s in [-1.,1.]
        ]),axis=0)
        hulls.append(cloud if len(cloud)<3 else cloud[ConvexHull(cloud).vertices])
    return hulls

HULLS = make_hulls()

def masks(x, n):
    z = np.broadcast_to(x, (len(GRID),2)).copy()
    u = GRID.copy()
    ok = {s:np.full(len(u), np.all(np.abs(x) <= [.5,2.]) and 4*x[0]**2+x[1]**2/4 <= 1.+1e-9) for s in range(3)}
    for i in range(n):
        limits = np.max(HULLS[i] @ NORMALS.T,axis=0)
        for s in ok:
            input_offset = DUALS[2]*EPS[i] if s==0 else limits[2]+(1.e-11 if i else 0.)
            ok[s] &= np.abs(u) <= 10. - input_offset + 1.e-9
        z = z + .1*np.column_stack([z[:,1], 5.*np.sin(z[:,0])+u])
        j = i+1
        hull = HULLS[j]
        limits = np.max(hull @ NORMALS.T,axis=0)
        energy = 4*z[:,0]**2+z[:,1]**2/4
        for s in ok:
            margins = DUALS*EPS[j] if s==0 else limits+1.e-11
            ok[s] &= np.all(np.abs(z) <= np.array([.5,2.])-margins[:2]+1.e-9, axis=1)
            if s==2:
                test = z[:,None,:]+hull[None,:,:]
                ok[s] &= np.max(4*test[:,:,0]**2+test[:,:,1]**2/4,axis=1) <= 1.+1.e-9
            else:
                ok[s] &= energy <= 1.-max(margins[3:])+1.e-9
        norm = np.sqrt(np.sum((z @ M)*z,axis=1))
        u = np.where(norm<=CON["terminal_margin"],z @ KF,z @ np.array([-30.,-14.]))
        cap = 10.-DUALS[2]*EPS[j]
        u = np.clip(u,-cap,cap)
    return {f"S{s}T{t}":v & (norm<=CON["r_max"]-(EPS[n] if t else CON["eps_inf"])+1.e-9)
            for s,v in ok.items() for t in (0,1)}


def audit(data):
    rows = []
    with np.load(data/"static_masks.npz", allow_pickle=False) as z:
        assert np.array_equal(GRID,z["grid"])
        for j,n in enumerate(z["horizons"]):
            for idx in IDS:
                for method, rebuilt in masks(z["states"][idx],int(n)).items():
                    m = z["methods"].tolist().index(method)
                    expected = np.unpackbits(z["packed"][j,m,idx],bitorder="little")[:len(GRID)].astype(bool)
                    rows.append([int(n),int(idx),method,int((expected!=rebuilt).sum())])
    assert all(row[-1]==0 for row in rows), [row for row in rows if row[-1]]
    snapshots=[]
    with (data/"static_witnesses.csv").open() as src:
        for w in csv.DictReader(src):
            if w["new"]!="S2T1" or w["old"]!="S1T1" or w["relation"]!="gained": continue
            n=int(w["N"]); idx=int(w["grid_index"])
            z=np.array([float(w["theta"]),float(w["omega"])])
            u=GRID[idx]; stages=[]
            for j in range(1,n+1):
                z=z+.1*np.array([z[1],5*np.sin(z[0])+u])
                v=HULLS[j]
                s1=4*z[0]**2+z[1]**2/4+np.max(v@NORMALS[3:].T)+1e-11
                s2=np.max(4*(z[0]+v[:,0])**2+(z[1]+v[:,1])**2/4)
                if s1>1.+1e-9: stages.append(dict(stage=j,center=z.tolist(),gradient=float(s1),direct=float(s2)))
                u=np.clip((KF if np.sqrt(z@M@z)<=CON["terminal_margin"] else [-30.,-14.]) @ z,
                          -10+DUALS[2]*EPS[j],10-DUALS[2]*EPS[j])
            labels=masks(np.array([float(w["theta"]),float(w["omega"])]),n)
            assert not labels["S1T1"][idx] and labels["S2T1"][idx] and stages
            snapshots.append(dict(horizon=n,state_id=int(w["state_id"]),grid_index=idx,u0=GRID[idx],rejected_stages=stages))
    return {"state_ids":IDS,"compared_labels":len(rows)*len(GRID),"mismatches":0,"hull_counts":[len(h) for h in HULLS],"witnesses":snapshots}

def check_closed(data):
    report=[]
    with np.load(data/"signals.npz") as ex:
        for n in (2,4,6,10):
            with np.load(data/f"steps_N{n}.npz") as rec:
                f=rec["f"]; a=rec["a"]; mode=a[...,0]; valid=(mode>=1)&(mode<=3)
                age=a[...,1]; birth=a[...,2]; t=np.arange(valid.shape[-1])
                assert np.array_equal(age[valid],np.broadcast_to(t-birth,age.shape)[valid])
                th,om,desired=f[...,0],f[...,1],f[...,2]; u=f[...,4]
                noise=ex["proposal_noise"][None,:,:]; w=ex["winds"][None,:,:]
                assert np.max(np.abs((desired-np.clip(-8*th-5*om+6*noise,-10,10))[valid]))<1e-12
                assert np.max(np.abs((f[...,6]-(th+.1*om))[valid]))<1e-12
                assert np.max(np.abs((f[...,7]-(om+.1*(5*np.sin(th)+u)+w))[valid]))<1e-12
                tail=mode==2; e=f[...,:2]-f[...,8:10]
                assert np.max(np.abs((f[...,10]+e@KF-u)[tail]),initial=0)<1e-10
                for k in range(1,n):
                    which=tail & (age==k) & np.isin(rec["methods"],["S1T0","S1T1","S2T0","S2T1"])[:,None,None]
                    err=e[which]
                    if len(err):
                        if k==1: assert np.max(np.abs(err[:,0]))<1e-12 and np.max(np.abs(err[:,1]))<=.01+1e-12
                        else:
                            h=ConvexHull(HULLS[k]).equations
                            assert np.max(err@h[:,:2].T+h[:,2])<1e-11
                assert np.all((f[...,11][valid]>=-1e-9)&(f[...,12][valid]>=-1e-9)&(f[...,13][valid]>=-1e-9))
                for j,name in enumerate(rec["methods"]):
                    seen=mode[j]!=0; ns=rec["control_time_ns"][j][seen]
                    report.append(dict(N=n,method=str(name),attempts=int(seen.sum()),executed=int(valid[j].sum()),median_us=float(np.median(ns)/1000),p95_us=float(np.percentile(ns,95)/1000),sum_s=float(ns.sum()/1e9)))
    return report

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=HERE.parent/"experiment/data")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    report=audit(args.data)
    timing=check_closed(args.data)
    (args.out/"independent.json").write_text(json.dumps(report,indent=2)+"\n")
    with (args.out/"online_callbacks.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=timing[0]);writer.writeheader();writer.writerows(timing)
    print(report["compared_labels"],"labels,",sum(x["executed"] for x in timing),"executed steps,",len(report["witnesses"]),"horizons with an incremental witness.")
