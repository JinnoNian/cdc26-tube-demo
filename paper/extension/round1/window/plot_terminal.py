"""Terminal-only mechanism figure from archived masks and paired episode data."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

here=Path(__file__).resolve().parent
data=here.parent/"original"/"terminal_ablation"


def rows(name):
    with (data/name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    summary=rows("grid_summary.csv")
    record=rows("paired_native_seeds.csv")
    with np.load(data/"grid_masks.npz") as raw:
        x=raw["states"]
        k=int(np.where(raw["horizons"]==4)[0][0])
        bit=(raw["finite"][k] & ~raw["fixed"][k])
        gain=np.unpackbits(bit,count=1001,axis=-1,bitorder="little").sum(axis=1)*20/1001
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#9cabb4",
                         "xtick.color":"#3f4a54","ytick.color":"#3f4a54","pdf.fonttype":42})
    fig,axs=plt.subplots(1,3,figsize=(10.6,3.35),gridspec_kw={"width_ratios":[1,1.1,1]})
    fig.subplots_adjust(left=.065,right=.985,bottom=.23,top=.82,wspace=.48)
    ax=axs[0]
    n=[int(f["horizon"]) for f in summary]
    for key,label,color,style in [("fixed","Fixed erosion","#9e5c24","--"),("finite","Finite-step erosion","#007a70","-")]:
        y=[int(f[key+"_states"])/20 for f in summary]
        ax.plot(n,y,style,color=color,lw=2,label=label)
    ax.set(xlabel="Prediction horizon",ylabel="States with a fresh plan (%)",ylim=(45,101),xticks=[2,6,10,15,20])
    ax.grid(axis="y",alpha=.15); ax.legend(frameon=False,loc="lower right",fontsize=7.8)
    ax.set_title("A   Fresh availability",loc="left",weight="bold",pad=9)
    ax=axs[1]
    u=np.linspace(0,2*np.pi,301)
    ax.plot(.5*np.cos(u),2*np.sin(u),color="#a5b0b5",lw=.7,zorder=0)
    idx=np.argsort(gain)
    ax.scatter(x[idx,0],x[idx,1],s=5,c=gain[idx],cmap="viridis",edgecolors="none",vmin=0,vmax=gain.max(),rasterized=True)
    cb=fig.colorbar(ax.collections[0],ax=ax,fraction=.047,pad=.05)
    cb.ax.tick_params(labelsize=7)
    ax.set(xlabel="Angle (rad)",ylabel="Rate (rad/s)",xlim=(-.52,.52),ylim=(-2.1,2.1))
    ax.set_title("B   Action-width gain, N = 4",loc="left",weight="bold",pad=9)
    ax=axs[2]
    rng=np.random.default_rng(8061)
    for j,h in enumerate((2,4,6,10)):
        val={}
        for row in record:
            if int(row["horizon"])==h and int(row["steps"])==150:
                val[(row["terminal_test"],int(row["seed"]))]=float(row["interv_sum"])/150
        seeds=sorted({s for name,s in val if ("finite",s) in val and ("fixed",s) in val})
        change=np.array([val["finite",s]-val["fixed",s] for s in seeds])
        avg=change.mean()
        lo,hi=np.quantile(rng.choice(change,(10000,len(change)),replace=True).mean(axis=1),[.025,.975])
        ax.errorbar(avg,j,xerr=[[avg-lo],[hi-avg]],fmt="o",color="#006c65",capsize=3)
    ax.axvline(0,color="#89989e",ls="--",lw=1)
    ax.set(yticks=range(4),yticklabels=["2  (37)","4  (43)","6  (49)","10  (50)"],
           xlabel="Change in mean |applied − proposed|",ylabel="Horizon (paired episodes)")
    ax.invert_yaxis(); ax.grid(axis="x",alpha=.15); ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_title("C   Paired intervention",loc="left",weight="bold",pad=9)
    fig.savefig(out/"terminal_erosion.pdf")
    fig.savefig(out/"terminal_erosion.png",dpi=165)
    plt.close(fig)

if __name__=="__main__":
    main()
