"""Render saved control and margin logs; no experiment is re-run."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

PALETTE={'original':('#637589','Original'),'control_tuned_single':('#a85b23','Action-tuned single'),
         'independent':('#8865ae','Independent'),'cross':('#007580','Cross-metric'),
         'polygon':('#192d48','Polygon tube'),'retuned':('#a85b23','Margin-tuned single')}
LINE={'original':(':','o'),'control_tuned_single':('--','D'),'independent':('-.','s'),'cross':('-','o'),
      'polygon':(':','^'),'retuned':('--','D')}


def read(path):
    with path.open() as f: return list(csv.DictReader(f))


def base_style():
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.labelsize':9,
                         'axes.titlesize':10,'axes.titleweight':'semibold','axes.labelcolor':'#24364a',
                         'text.color':'#172639','xtick.color':'#45566b','ytick.color':'#45566b',
                         'axes.edgecolor':'#a6b3c0','axes.spines.right':False,'axes.spines.top':False,
                         'axes.linewidth':.75,'xtick.labelsize':8,'ytick.labelsize':8,
                         'pdf.fonttype':42,'ps.fonttype':42,'axes.axisbelow':True})


def export(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.06)
    fig.savefig(out/(name+'.png'),dpi=190,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out=a.out;out.mkdir(exist_ok=True,parents=True)
    rows=read(a.data/'first_action_summary.csv')+read(a.control/'first_action_summary.csv')
    entries={(int(r['N']),r['method']):r for r in rows}
    methods=('control_tuned_single','independent','cross','polygon')
    steps=np.array([2,4,6,10,15,20])
    ci=read(a.control/'intervention_ci.csv')
    base_style()
    fig=plt.figure(figsize=(7.6,5.55))
    gs=fig.add_gridspec(2,2,left=.10,right=.975,top=.89,bottom=.115,
                        width_ratios=(1.45,1.),height_ratios=(1.22,1.),wspace=.52,hspace=.75)
    ax=fig.add_subplot(gs[0,0])
    for method in methods:
        y=[float(entries[n,method]['width_trapezoid'])-
           float(entries[n,'original']['width_trapezoid']) for n in steps]
        color,label=PALETTE[method];style,mark=LINE[method]
        ax.plot(steps,y,color=color,label=label,ls=style,marker=mark,lw=1.65,ms=4,mfc='white',mew=1.)
    ax.set(xlabel='Prediction horizon',ylabel='Mean grid width minus original',xticks=steps,xlim=(1.5,20.5))
    ax.grid(axis='y',color='#dce4e9',lw=.6)
    ax.set_title('A   Added first-action width',loc='left',pad=9)
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.52,1.005),ncol=4,frameon=False,
               handlelength=2.6,columnspacing=1.35,fontsize=8)
    ax=fig.add_subplot(gs[0,1])
    for i,method in enumerate(('original',)+methods):
        count=int(entries[10,method]['fresh'])
        name=PALETTE[method][1]
        ax.plot([1918,count],[i,i],color='#c1cbd2',lw=1.1)
        ax.scatter(count,i,s=30,c=PALETTE[method][0],zorder=3)
        ax.text(count+.9,i,f'{count:,}',va='center',fontsize=8)
    ax.set(xlim=(1918,1946),xticks=[1920,1930,1940],yticks=range(5),
           yticklabels=[PALETTE[m][1] for m in ('original',)+methods],xlabel='States with a certificate')
    ax.set_ylim(-.6,4.6);ax.invert_yaxis();ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False);ax.grid(axis='x',color='#e0e6ea',lw=.6)
    ax.set_title('B   N = 10  ·  2,000 states',loc='left',pad=9)
    ax=fig.add_subplot(gs[1,:])
    ci_by={v['reference']:v for v in ci}
    refs=('original','control_tuned_single','independent','polygon')
    ax.axvline(0,color='#748393',lw=.9,ls=(0,(3,2)))
    for i,ref in enumerate(refs):
        r=ci_by[ref];mu=float(r['paired_difference']);low=float(r['lower95']);high=float(r['upper95'])
        ax.errorbar(mu,i,xerr=[[mu-low],[high-mu]],fmt='o',ms=5.2,color=PALETTE[ref][0],capsize=3.1,lw=1.7)
    ax.set(yticks=range(len(refs)),yticklabels=[PALETTE[m][1] for m in refs],ylim=(-.6,3.6),
           xlabel='Mean action correction, cross-metric minus comparator')
    ax.invert_yaxis();ax.grid(axis='x',color='#dce4e9',lw=.6);ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
    ax.set_title('C   Closed-loop intervention at N = 10  ·  50 paired episodes, 95% bootstrap intervals',
                 loc='left',pad=10,fontsize=9.4)
    export(fig,out,'pendulum_control')

    rows=read(a.data/'margins.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.25,4.85))
    fig.subplots_adjust(left=.10,right=.98,top=.85,bottom=.11,hspace=.55,wspace=.33)
    raw=('original','retuned','independent','cross','polygon')
    for ax,(channel,label,letter) in zip(axes.flat,[('theta','Angle margin (rad)','A'),('omega','Rate margin (rad/s)','B'),
                                                    ('input','Tracking input margin','C'),('barrier','Safety-function margin','D')]):
        for m in raw:
            series=[r for r in rows if r['method']==m]
            line=LINE[m][0]; color,name=PALETTE[m]
            ax.plot([int(r['k']) for r in series],[float(r[channel]) for r in series],
                    color=color,ls=line,lw=1.7,label=name,alpha=.95)
        ax.set_title(letter+'   '+label,loc='left',pad=5)
        ax.set(xticks=[0,5,10,15,20],xlim=(0,20),xlabel='Prediction step')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',color='#dce4e9',lw=.6)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,1.),ncol=3,frameon=False,fontsize=8)
    export(fig,out,'pendulum_margins')

if __name__=='__main__':main()
