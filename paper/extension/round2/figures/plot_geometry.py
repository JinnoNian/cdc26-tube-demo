"""Figure 2 from archived polygon and radial readouts (no generated imagery)."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from plot_style import WIDTH, TEXT, MUTED, GRID, S1, S2, grid, load_rows, plt, save, title

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    v=load_rows(args.data/"geometry_vertices.csv")
    rays=load_rows(args.data/"stage_test_rays.csv")
    audit=json.loads((args.data/"geometry.json").read_text())
    fig,axs=plt.subplots(1,2,figsize=(WIDTH,2.8))
    fig.subplots_adjust(left=.095,right=.978,bottom=.19,top=.86,wspace=.42)
    a,b=axs
    stages=["infty","10","3","2","1"]
    colors=["0.2","0.0","0.26","0.40","0.12"]
    styles=[":","-","--","-.","-"]
    handles=[]
    for k,color,ls in zip(stages,colors,styles):
        xy=np.array([[float(x["theta"]),float(x["omega"])] for x in v if x["age"]==k])*1000
        loop=np.vstack([xy,xy[:1]])
        a.plot(loop[:,0],loop[:,1],linestyle=ls,color=color,lw=1.25 if k=="10" else .95)
        mark={"1":"s","10":"o"}.get(k)
        if mark:
            a.plot(xy[:,0],xy[:,1],ls="none",marker=mark,color=color,ms=2.6,mew=.65,
                   mfc="white" if k=="1" else color)
        lab=r"$\infty$" if k=="infty" else k
        handles.append(Line2D([],[],color=color,ls=ls,lw=1,marker=mark,ms=2.7,mfc="white" if k=="1" else color,label=lab))
    # Global gradient support in the physical angle-rate coordinate basis.
    support=1000*audit["barrier_gradient_support"]
    x=np.linspace(4.85,8.4,50)
    a.plot(x,4*x-support,lw=.9,color=TEXT,ls=(0,(2,2)))
    a.annotate(r"$(4,-1)$ support line",xy=(7.25,4*7.25-support),xytext=(1.6,-23.9),
               ha="center",fontsize=8.0,arrowprops={"arrowstyle":"-","color":MUTED,"lw":.55})
    a.set(xlim=(-10.8,10.8),ylim=(-26.,22.5),xticks=[-10,-5,0,5,10],yticks=[-20,-10,0,10,20],
          xlabel=r"Angle error $e_\theta$ (mrad)",ylabel=r"Rate error $e_\omega$ (mrad/s)")
    grid(a,"both")
    title(a,"a",r"Relaxed error hull by age $k$")
    a.legend(handles=handles[::-1],loc="upper right",bbox_to_anchor=(.99,.999),
             handlelength=1.15,handletextpad=.22,columnspacing=.54,ncol=5,frameon=False,borderpad=0)
    phi=np.array([float(r["phi_deg"]) for r in rays])
    base=np.array([float(r["radial_erosion_pct_S1"]) for r in rays])
    direct=np.array([float(r["radial_erosion_pct_S2"]) for r in rays])
    b.plot(phi,base,color=S1,lw=1.6,ls="--")
    b.plot(phi,direct,color=S2,lw=1.65)
    loss=100*(1.-np.linalg.norm(np.array(audit["probe"]["z"])*[2,.5]))
    b.scatter([90],[loss],s=20,facecolors="white",marker="D",edgecolors="black",lw=.9,zorder=3)
    b.annotate(r"$z=(0,1.97)$",xy=(90,loss),xytext=(106,loss+.14),
               fontsize=8.0,va="bottom",arrowprops={"arrowstyle":"-","lw":.6,"color":MUTED})
    b.text(9,base[0]+.065,"S1  Gradient support",color=S1,fontsize=8.0,va="bottom")
    b.text(5,.37,"S2  Quadratic vertices",color=S2,fontsize=8.0)
    b.set(xlabel=r"Nominal direction in $Q^{1/2}z$ coordinates (deg)",
          ylabel="Radial erosion (% of unit radius)",xlim=(0,180),ylim=(0,2.57),
          xticks=[0,45,90,135,180],yticks=[0,.5,1.,1.5,2.,2.5])
    grid(b,"y");title(b,"B","Quadratic safety test at age 10")
    save(fig,args.out,"fig2_geometry")


if __name__=="__main__":
    main()
