"""Create the registered factorial and backup figures from the official experiment CSVs."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from plot_style import WIDTH, TEXT, MUTED, GRID, STAGE, S0, S1, S2, MARKER, LINE, grid, load_rows, plt, save, title

HERE=Path(__file__).resolve().parent
STAGES=("S0","S1","S2")
HORIZONS=(2,4,6,10)
CONTRASTS=(("S0T1","S0T0","Terminal erosion"),("S1T1","S0T1","Error geometry"),("S2T1","S1T1","Quadratic test"))
METHODS=tuple(f"{s}{t}" for s in STAGES for t in ("T0","T1"))


def keyed(records):
    return {(r["method"],int(r["N"])):r for r in records}

def available_axes(ax,stats,field,label):
    offsets=(-.23,0,.23)
    for iy,n in enumerate(HORIZONS):
        for stage,offset in zip(STAGES,offsets):
            pair=[float(stats[(stage+t,n)][field]) for t in ("T0","T1")]
            y=iy+offset
            color=STAGE[stage]
            ax.plot(pair,[y,y],lw=.85,color=color,ls=LINE[stage],zorder=2)
            # If both terminal tests coincide, retain the outer ring of T0.
            ax.scatter(pair[:1],[y],marker=MARKER[stage],s=24,facecolor="white",
                       edgecolor=color,linewidth=.85,zorder=3)
            ax.scatter(pair[1:],[y],marker=MARKER[stage],s=8.5,facecolor=color,
                       edgecolor=color,linewidth=.55,zorder=4)
    ax.set(yticks=range(len(HORIZONS)),yticklabels=HORIZONS,ylim=(3.40,-.40),xlabel=label,ylabel="Horizon")
    for yy in (.5,1.5,2.5):
        ax.axhline(yy,color=GRID,lw=.35,zorder=0)
    grid(ax,"x")
    ax.xaxis.set_major_locator(MaxNLocator(4,integer=field=="fresh"))


def factorial(data,out):
    stats=keyed(load_rows(data/"static_summary.csv"))
    pairs={(r["new"],r["old"],int(r["N"])):r for r in load_rows(data/"contrasts.csv")}
    for config in METHODS:
        for n in HORIZONS:
            assert int(stats[(config,n)]["states"])==2000
    fig=plt.figure(figsize=(WIDTH,4.80))
    gs=fig.add_gridspec(2,1,left=.080,right=.986,top=.864,bottom=.115,hspace=.90,height_ratios=[1.16,1])
    g=gs[0].subgridspec(1,2,wspace=.31)
    ax,bx=[fig.add_subplot(g[0,i]) for i in range(2)]
    available_axes(ax,stats,"fresh","States with at least one certified action")
    available_axes(bx,stats,"width_mean","Mean certified width (input span = 20)")
    title(ax,"a","Fresh certificates (2,000 states)")
    title(bx,"b","Certified first-input width")
    keys=[Line2D([],[],ls=LINE[s],lw=1,color=STAGE[s],marker=MARKER[s],mfc="white",ms=4,
                 label=label) for s,label in zip(STAGES,("S0 Metric","S1 Gradient","S2 Vertices"))]
    keys += [Line2D([],[],ls="",mfc="white",mec=TEXT,marker="o",ms=4.5,label="T0 Fixed"),
             Line2D([],[],ls="",mfc=TEXT,mec=TEXT,marker="o",ms=3.5,label="T1 Finite-step")]
    fig.legend(handles=keys,bbox_to_anchor=(.54,.995),loc="upper center",ncol=5,frameon=False,
               handlelength=1.65,columnspacing=1.5,handletextpad=.45)
    sub=gs[1].subgridspec(1,3,wspace=.55)
    ylo=.095
    for j,(new,old,name) in enumerate(CONTRASTS):
        x=fig.add_subplot(sub[0,j]); col=STAGE[new[:2]]
        vals=[pairs[new,old,n] for n in HORIZONS]
        effect=np.array([float(row["difference"]) for row in vals])
        low=np.array([float(row["lower95"]) for row in vals]);high=np.array([float(row["upper95"]) for row in vals])
        nums=[int(row["n_paired"]) for row in vals]
        assert np.isfinite(effect).all() and np.all(low<=high) and min(nums)>0
        x.errorbar(effect,np.arange(4),xerr=[effect-low,high-effect],fmt=MARKER[new[:2]],
                   color=col,mfc=col,ms=4.0,mew=.8,elinewidth=1.0,capsize=2.5,zorder=4)
        x.axvline(0,color=MUTED,ls=(0,(2,2)),lw=.8,zorder=1)
        x.set(yticks=range(4),yticklabels=[f"{n} ({k})" for n,k in zip(HORIZONS,nums)],ylim=(3.35,-.35))
        minx=min(0.,low.min());maxx=max(0.,high.max());pad=max((maxx-minx)*.18,.0002)
        x.set_xlim(minx-pad,maxx+pad)
        x.tick_params(axis="y",length=0,pad=3)
        x.xaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
        x.set_title(f"{new} − {old}",fontsize=8.5,loc="left",color=TEXT)
        grid(x,"x")
        if j==0:
            ylo=x.get_position().y1
    fig.text(.080,ylo+.100,"(c)  Change in mean absolute intervention",size=9.5)
    fig.text(.080,ylo+.062,"Rows give horizon (paired episodes); bars show 95% intervals.",size=8.0)
    fig.text(.535,.016,"Mean paired difference in |applied − proposed|",ha="center",va="bottom",size=8.5)
    save(fig,out,"fig1_factorial")


def stress_trace(data,out):
    records=load_rows(data/"stress.csv")
    # Registration selects this fixed method, seed and interruption window before testing.
    seed=862000
    trace=[r for r in records if int(r["seed"])==seed and int(r["N"])==10 and r["method"]=="S2T1"]
    if not trace or trace[0]["mode"]=="no_init":
        raise ValueError("The prespecified time series is unavailable. Report no-init explicitly with separate registered fallback path.")
    t=np.array([int(r["t"]) for r in trace]); assert list(t)==list(range(150))
    assert all(bool(int(r["skipped"])) == (10<=int(r["t"])<=23) for r in trace)
    series=lambda k: np.array([float(r[k]) for r in trace])
    modes=np.array([r["mode"] for r in trace]); age=series("age")
    stats=keyed(load_rows(data/"closed_summary.csv"))
    fig=plt.figure(figsize=(WIDTH,4.12))
    gs=fig.add_gridspec(4,2,left=.097,right=.992,top=.817,bottom=.12,
                        hspace=.18,wspace=.36,height_ratios=[1.15,1.15,.87,.32],
                        width_ratios=[1.68,1.])
    ax=fig.add_subplot(gs[0,0]); bx=fig.add_subplot(gs[1,0],sharex=ax)
    cx=fig.add_subplot(gs[2,0],sharex=ax); strip=fig.add_subplot(gs[3,0],sharex=ax)
    for a in (ax,bx,cx):
        a.axvspan(9.5,23.5,color="0.94",lw=0,zorder=-2)
        a.tick_params(axis="x",labelbottom=False,length=0)
        grid(a,"y")
    display=35
    view=t<display
    ax.plot(t[view],series("theta")[view]/.5,color="black",marker="o",ms=2.0,label=r"$\theta / 0.5$")
    ax.plot(t[view],series("omega")[view]/2,color="0.3",ls="--",label=r"$\omega / 2$")
    ax.set_ylabel("Scaled state")
    ax.yaxis.set_major_locator(MaxNLocator(3))
    bx.step(t[view],series("desired")[view],where="mid",color="0.35",ls="--",lw=1.1,label="Clipped proposal")
    bx.step(t[view],series("applied")[view],where="mid",color=S2,lw=1.3,marker=".",markevery=2,ms=2.1,label="Applied")
    fig.legend(handles=ax.lines+bx.lines,loc="center left",bbox_to_anchor=(.092,.865),ncol=4,
               frameon=False,columnspacing=.85,handlelength=1.15,handletextpad=.35,borderpad=0)
    bx.set(ylabel="Input",yticks=[-10,0,10],ylim=(-12,13.5))
    cx.step(t[view],age[view],where="mid",color=TEXT,lw=1.25)
    cx.set_ylabel(r"Age $\ell$ (steps)");cx.set_ylim(-.6,max(age[view].max()*1.17,11))
    cx.yaxis.set_major_locator(MaxNLocator(3,integer=True))
    mode_style={"fresh":("white",""),"tail":("0.86","///"),"terminal":("0.20","")}
    # Label entire contiguous intervals; even a photocopy preserves the mode.
    starts=np.r_[0,np.flatnonzero(modes[view][1:]!=modes[view][:-1])+1]
    for j,end in zip(starts,np.r_[starts[1:],display]):
        mode=modes[j]
        shade,hatch=mode_style[mode]
        strip.add_patch(Rectangle((j-.5,0),end-j,1,fc=shade,ec="black",hatch=hatch,lw=.5))
        strip.text((j+end-1)/2,.5,mode.capitalize(),ha="center",va="center",
                   fontsize=7.6,color="white" if mode=="terminal" else "black",
                   bbox=dict(facecolor=shade,edgecolor="none",pad=.15))
    strip.set(yticks=[],xlabel="Control update t",ylabel="Mode",xlim=(-.5,display-.5),ylim=(0,1),xticks=[0,5,10,15,20,25,30])
    strip.tick_params(axis="x",length=2);strip.set_ylabel("Mode",rotation=0,ha="right",va="center")
    for side in strip.spines.values():side.set_visible(False)
    sx=fig.add_subplot(gs[:,1]);sx.axis("off")
    fig.text(sx.get_position().x0,.915,"100 seeds, 150 updates per run",size=8.0)
    xpos=np.array([.005,.34,.57,.77,.98])
    heading=["Method","Init","Fresh","Tail","Term."]
    # Report counts as integers so rare backup steps cannot round to zero.
    for j,(xp,key) in enumerate(zip(xpos,heading)):
        sx.text(xp,.98,key,ha="left" if j==0 else "right",fontsize=8.2,transform=sx.transAxes)
    for conf,y in zip(METHODS,np.linspace(.87,.31,6)):
        row=stats[conf,10]
        assert int(row["episodes"])==100 and sum(int(row[k]) for k in ("fresh","tail","terminal"))==int(row["executed_steps"])
        vals=[conf,f'{int(row["initialized"])}',f'{int(row["fresh"]):,}',str(row["tail"]),str(row["terminal"])]
        for j,(xp,val) in enumerate(zip(xpos,vals)):
            sx.text(xp,y,val,ha="left" if j==0 else "right",transform=sx.transAxes,
                    fontsize=8.2,color=TEXT)
    sx.plot([0,1],[1.057,1.057],color=TEXT,lw=.65,clip_on=False,transform=sx.transAxes)
    sx.plot([0,1],[.951,.951],color=TEXT,lw=.45,transform=sx.transAxes)
    sx.plot([0,1],[.27,.27],color=TEXT,lw=.65,transform=sx.transAxes)
    total_loss=sum(int(stats[c,10]["certificate_loss"]) for c in METHODS)
    restarts=sum(int(stats[c,10]["init_failed"]) for c in METHODS)
    sx.text(0,.12,f"Initialization failures: {restarts} / 600",fontsize=8.0,transform=sx.transAxes)
    sx.text(0,.045,f"Certificate losses: {total_loss}",fontsize=8.0,transform=sx.transAxes)
    fig.text(.097,.96,"(a)  Scheduled interruption",size=9.5)
    fig.text(.097,.915,r"S2T1, $N=10$, fresh search skipped at $t=10$–23",size=8.0)
    fig.text(sx.get_position().x0,.96,r"(b)  Natural runs, $N=10$",size=9.5)
    save(fig,out,"fig3_backup")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=HERE.parent/"experiment"/"data")
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    factorial(args.data,args.out)
    stress_trace(args.data,args.out)

if __name__=="__main__":
    main()
