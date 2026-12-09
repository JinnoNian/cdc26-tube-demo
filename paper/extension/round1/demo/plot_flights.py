"""Render the scientific transfer figure and a synchronized, true-scale flight replay."""
import argparse
import csv
from itertools import product
from pathlib import Path
import json
import os
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cdc26-flight-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_demo import flight, rigid

INK = "#1b3445"
TEAL = "#007d75"
ORANGE = "#bd542f"
PURPLE = "#6858a2"
GRAY = "#84909a"
plt.rcParams.update({"font.size":8, "axes.labelsize":8,"axes.titlesize":9,"font.family":"DejaVu Sans",
                     "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#b3bdc1","xtick.color":INK,
                     "ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def grid(ax):
    ax.grid(axis="y", color="#e7ecee", linewidth=.65)
    ax.set_axisbelow(True)


def figure(data, out):
    tr = rows(data/"training_validation.csv")
    g = rows(data/"rigid_guarded_episodes.csv")
    u = rows(data/"rigid_unguarded_episodes.csv")
    pol = json.loads((data/"policy_check.json").read_text())
    specs=[("rl","RL only"),("open","Open-loop Lipschitz"),("euclidean","Euclidean"),("contraction","Contraction"),("exact","Exact support")]
    fig = plt.figure(figsize=(7.4,4.25))
    gs=fig.add_gridspec(2,2,width_ratios=(1,1.28),hspace=.70,wspace=.40,left=.09,right=.985,bottom=.145,top=.90)
    a=fig.add_subplot(gs[0,0]); grid(a)
    it=np.array([int(x["iteration"]) for x in tr]); rm=np.array([float(x["RMSE_m"]) for x in tr])
    best=pol["best_validation_iteration"]
    a.plot(it, rm, color=TEAL,lw=1.65); a.plot(best,rm[best], "o",color=ORANGE,ms=4)
    a.annotate("selected checkpoint", (best,rm[best]), xytext=(31,2.65),fontsize=7,
               arrowprops={"arrowstyle":"-","lw":.7,"color":ORANGE})
    a.set(xlabel="ARS update",ylabel="Validation RMSE (m)",xlim=(0,73),ylim=(0,4.65),xticks=[0,24,48,72],yticks=[0,2,4])
    a.set_title("A   Policy training",loc="left",fontweight="bold")
    c=fig.add_subplot(gs[1,0]); grid(c)
    with np.load(data/"rigid_guarded_N12_contraction.npz") as f:
        x=f["states"]; action=f["actions"]
    A=np.kron(flight.A,np.eye(3));B=np.kron(flight.B[:,None],np.eye(3)); M=np.kron(flight.M,np.eye(3))
    e=x[:,1:] - x[:,:-1]@A.T - action@B.T
    q=np.sqrt(np.einsum("bti,ij,btj->bt",e,M,e))/flight.WM
    t=flight.DT*np.arange(1,q.shape[1]+1)
    c.fill_between(t,q.min(axis=0),q.max(axis=0),color="#cae3de",lw=0,label="8-flight range")
    c.plot(t,np.median(q,axis=0),color=TEAL,lw=1,label="median")
    c.axhline(1,color=ORANGE,ls="--",lw=1)
    c.text(.98,.88,f"{(q>1+1e-7/flight.WM).sum()}/{q.size} above bound",ha="right",transform=c.transAxes,fontsize=7)
    c.set(xlabel="Time (s)",ylabel="Residual / model bound",xlim=(0,16),xticks=[0,4,8,12,16])
    c.set_ylim(0,.08+1.18*q.max()); c.set_title("C   Rigid-body model error",loc="left",fontweight="bold")
    c.legend(loc="upper left",borderaxespad=.3,frameon=False,handlelength=1.1,fontsize=6)
    b=fig.add_subplot(gs[:,1]); b.set_title("B   Closest approach to a wall",loc="left",fontweight="bold")
    b.axvspan(-2,0,color="#faf1ed",zorder=0); b.axvline(0,color=INK,ls="--",lw=.85)
    for i,(method,label) in enumerate(specs):
        pair=[]
        for batch,mark,col,dy in ((u,"x",ORANGE,-.12),(g,"o",TEAL,.12)):
            vals=np.array([float(row["closestWallM"]) for row in batch if row["horizon"]=="12" and row["method"]==method])
            off=np.linspace(-.043,.043,len(vals))
            b.scatter(vals, i+dy+off, marker=mark, facecolors="none" if mark=="o" else col,
                      edgecolors=col if mark=="o" else None, s=15, lw=.85)
            pair.append(vals)
        for j,(v0,v1) in enumerate(zip(*pair)):
            y=i+np.linspace(-.043,.043,len(pair[0]))[j]
            b.plot([v0,v1],[y-.12,y+.12],lw=.45,color="#a8b3b6",zorder=0)
    b.set(yticks=range(5),yticklabels=[v for _,v in specs],ylim=(4.6,-.65),xlim=(-2.02,1.85),
          xlabel="Minimum center clearance (m)",xticks=[-2,-1,0,1]); b.tick_params(axis="y",length=0,pad=2,labelsize=7)
    b.legend(handles=[Line2D([],[],marker="o",mfc="none",mec=TEAL,ls="none",label="Reserve on"),
                      Line2D([],[],marker="x",color=ORANGE,ls="none",label="Reserve off")],
             loc="lower left",bbox_to_anchor=(.00,-.02),frameon=False,fontsize=7,ncol=2,handlelength=.8,columnspacing=.9)
    b.spines["left"].set_visible(False)
    fig.savefig(out/"flight_transfer.pdf")
    fig.savefig(out/"flight_transfer.png",dpi=200)
    plt.close(fig)


def animation(data, out):
    # The first held-out paired seed is fixed before selecting trajectories.
    seed=rigid.HELD_OUT_SEED
    methods=[("rl","Unfiltered RL",ORANGE),("contraction","Contraction PSF",TEAL),("exact","Exact-support MPC",PURPLE)]
    flights=[]
    for method,title,color in methods:
        with np.load(data/f"rigid_guarded_N12_{method}.npz") as d:
            idx=np.flatnonzero(d["seed"]==seed).item()
            flights.append({k: d[k][idx] for k in ("states","goals","quaternions_xyzw","status")})
    corners=np.array(list(product(*flight.BOUNDS)))
    edges=[(x,y) for i,x in enumerate(corners) for y in corners[i+1:] if np.count_nonzero(x!=y)==1]
    fig=plt.figure(figsize=(10.6,4.18),dpi=100,facecolor="white")
    fig.text(.03,.94,"A frozen policy, three flights",fontsize=16,fontweight="bold")
    fig.text(.03,.887,f"Rigid-body simulation  /  paired seed {seed}  /  prediction horizon 12  /  identical gust sequence",fontsize=9,color="#526571")
    fig.text(.03,.045,"Dashed path: commanded reference.  Wireframe: center geofence.  Rotor positions follow the logged attitude and model arm length.",fontsize=8,color="#526571")
    axes,curves,markers,rotors,modes=[],[],[],[],[]
    lim=np.array([[-5.20,6.96],[-3.85,5.85],[.0,5.4]])
    rotor=np.c_[rigid.ROTOR_X,rigid.ROTOR_Y,np.zeros(4)]
    for i,((method,name,col),d) in enumerate(zip(methods,flights)):
        left=.018+i*.327
        ax=fig.add_axes([left,.125,.325,.68],projection="3d",proj_type="ortho")
        for a,b in edges:
            ax.plot(*np.stack((a,b)).T,color="#a1b3b9",lw=.8,alpha=.8)
        ax.plot(*d["goals"].T,color=GRAY,ls="--",lw=1.10)
        for axis,l in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),lim):
            axis(*l)
        ax.set_box_aspect(np.diff(lim,axis=1).ravel());ax.view_init(elev=22,azim=-48)
        ax.set_axis_off()
        fig.text(left+.028,.80,name,fontsize=11,fontweight="bold",color=col)
        c,=ax.plot([],[],[],color=col,lw=2.05)
        dot,=ax.plot([],[],[],"o",ms=3,color=col)
        craft,=ax.plot([],[],[],lw=.9,color=INK)
        axes.append(ax);curves.append(c);markers.append(dot);rotors.append(craft)
        modes.append(fig.text(left+.028,.116,"",fontsize=8.5,color=INK))
    stamp=fig.text(.97,.94,"",ha="right",fontsize=12,color=INK)
    # Five recorded control samples per second; play at twice physical speed.
    writer=PillowWriter(fps=10)
    with writer.saving(fig,str(out/"frozen_policy_flight.gif"),dpi=90):
        for k in range(len(flights[0]["states"])):
            for i,d in enumerate(flights):
                p=d["states"][:k+1,:3]; center=p[-1]
                curves[i].set_data_3d(*p.T);markers[i].set_data_3d(*center[:,None])
                tips=Rotation.from_quat(d["quaternions_xyzw"][k]).apply(rotor)+center
                arms=np.vstack([[center,tip] for tip in tips])
                rotors[i].set_data_3d(*arms.T)
                margin=rigid.position_clearance(center)
                modes[i].set_text(f"Center clearance  {margin:+.2f} m")
                modes[i].set_color(ORANGE if margin<0 else INK)
            stamp.set_text(f"{k*flight.DT:04.1f} s")
            writer.grab_frame()
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE/"verified")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    figure(args.data,args.out)
    animation(args.data,args.out)
