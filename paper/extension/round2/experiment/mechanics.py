"""CDC 2026 matched-plan R2 certification; single-native-thread runtime."""
import csv
import ctypes as ct
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
R1=HERE.parents[1]/"round1"
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"sim"))
import psf
from availability import sample_states
sys.path.insert(0,str(R1/"theory"))
from hexagon import closed_vertices
from check_pendulum_bank import CLOW
sys.path.insert(0,str(R1/"pendulum"))
import compare as r1

NSET=(2,4,6,10)
MAIN=("S0T0","S0T1","S1T0","S1T1","S2T0","S2T1")
METHODS=MAIN+("AT1","IT1","XT1")
CONTRASTS=(("S0T1","S0T0"),("S1T1","S0T1"),("S2T1","S1T1"))
PRIMARY_SEED=861021
EP_START=862000
EPISODES=100
LENGTH=150
BOOTSEED=863001
D=ct.c_double
I=ct.c_int
P=ct.POINTER(D)
B=ct.POINTER(ct.c_uint8)


def read(path):
    return json.loads(path.read_text())


def csvout(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical_vertices(k):
    pts=closed_vertices(k,(1-CLOW)/2)
    return [(p,q-p) for p,q in pts]


def paired_vertices(k):
    pts=physical_vertices(k)
    if k==0:
        return [(Fraction(0),Fraction(0))]
    return [(p,q) for p,q in pts if (p>0 or (p==0 and q>0))]


def tables(stage):
    H=max(NSET)
    if stage in ("S1","S2"):
        tab=np.zeros((H+1,4))
        pair=np.zeros((H+1,3,3))
        for k in range(H+1):
            v=np.array(paired_vertices(k),float)
            rows=np.array([[1.,0.],[0.,1.],psf.KF,[4.,1.],[4.,-1.]])
            support=np.max(np.abs(rows@v.T),axis=1)
            # Retain the tiny R1 polygon numerical inflation on the common rows.
            tab[k]=np.r_[support[:3],max(support[3:])]+(1e-11 if k else 0.)
            pair[k,:len(v),0]=8*v[:,0]
            pair[k,:len(v),1]=.5*v[:,1]
            pair[k,:len(v),2]=4*v[:,0]**2+.25*v[:,1]**2
        return tab,pair
    if stage=="S0": metric=psf.M;rate=psf.RHO
    if stage=="A":
        metric=np.array(read(R1/"pendulum/control_data/fit.json")["metric"])
        rate=r1.gamma(metric,metric)
    if stage in ("I","X"):
        design=read(R1/"pendulum/data/design.json")
        bank=np.array(design["metrics"]);G=np.array(design["gamma"])
        t,_=r1.propagate(bank,G,stage=="X")
    else:
        t,_=r1.propagate([metric],np.array([[rate]]),False)
    return np.ascontiguousarray(t[:H+1]),np.zeros((H+1,3,3))


class Plant(ct.Structure):
    _fields_=[(k,D) for k in ("dt","g","umax","theta_max","omega_max","ftol","m00","m01",
                                "m11","clip_switch","kf0","kf1","kp0","kp1")]


def ptr(a):
    return a.ctypes.data_as(P)


class Engine:
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory()
        lib=Path(self.temp.name)/"kernel.so"
        compiler=os.environ.get("CXX","c++")
        cmd=[compiler,"-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
             str(HERE/"kernel.cpp"),"-o",str(lib)]
        subprocess.run(cmd,check=True)
        self.lib=ct.CDLL(str(lib))
        args=[ct.POINTER(Plant),P,P,P,I,I,D,P,I]
        self.lib.grid_masks.argtypes=args+[P,I,B]
        self.lib.grid_masks.restype=None
        self.lib.solve.argtypes=args+[D,D,D,P,ct.POINTER(I)]
        self.lib.solve.restype=I
        self.plant=Plant(psf.DT,psf.G,psf.UMAX,psf.THETA_MAX,psf.OMEGA_MAX,psf.FTOL,
                         psf.M[0,0],psf.M[0,1],psf.M[1,1],psf.R_ZFP,*psf.KF,*psf.KPLAN)
        self.eps=psf.margins("proposed",max(NSET))
        self.clip=psf.UMAX-psf.G_M*self.eps
        self.tab={s:tables(s) for s in ("S0","S1","S2","A","I","X")}
        self.calls={}
        for method in METHODS:
            stage,term=method.split("T")
            m,p=self.tab[stage]
            for n in NSET:
                r=psf.R_ZFP if term=="0" else psf.R_TERM-self.eps[n]
                self.calls[method,n]=[ct.byref(self.plant),ptr(m),ptr(p),ptr(self.clip),
                                      n,int(stage=="S2"),r,ptr(psf.U_GRID),len(psf.U_GRID)]

    def masks(self,states,method,n):
        states=np.ascontiguousarray(states,dtype=np.float64)
        bits=np.zeros((len(states),(len(psf.U_GRID)+7)//8),dtype=np.uint8)
        self.lib.grid_masks(*self.calls[method,n],ptr(states),len(states),bits.ctypes.data_as(B))
        return bits

    def solve(self,x,desired,method,n):
        plan=np.empty((n+1,3))
        plan[-1,2]=np.nan
        count=I(0)
        idx=self.lib.solve(*self.calls[method,n],x[0],x[1],desired,ptr(plan),ct.byref(count))
        return idx,plan,count.value


def exogenous(seed):
    rng=np.random.default_rng(seed)
    q=rng.uniform(.2,.6)
    phi=rng.uniform(0,2*np.pi)
    x=q*np.array([psf.THETA_MAX*np.cos(phi),psf.OMEGA_MAX*np.sin(phi)])
    return x,rng.uniform(-psf.WBAR,psf.WBAR,LENGTH),rng.standard_normal(LENGTH)


def geometry_rows():
    return [dict(k=k,vertex=j,vtheta=float(p),vomega=float(q)) for k in range(max(NSET)+1)
            for j,(p,q) in enumerate(physical_vertices(k))]
