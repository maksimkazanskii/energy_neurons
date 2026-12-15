#!/usr/bin/env python3
"""Three-panel horizontal publication figure (a, b, c), without noise diagnostics."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LINE_ALPHA, FILL_ALPHA, LINE_WIDTH, MARKER_SIZE = .65, .15, 2., 4.
DIMENSION_COLORS = {2:'#08519c',4:'#2171b5',8:'#6baed6',16:'#bdd7e7',32:'#fdd0a2',64:'#fdae6b',128:'#e6550d',256:'#a63603',512:'#6a51a3'}
# Match 2by2_plot.py: 15 x 4.2 inch three-panel canvas, 11-pt labels,
# 10-pt ticks, 13-pt bold panel letters, 9-pt legend.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelsize':11,'axes.titlesize':11,
                     'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,
                     'pdf.fonttype':42,'ps.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})


def draw(ax, df, metric, ylabel, xcol, title, panel, fraction=False, legend=True):
    mean_col, sd_col = metric+'_mean', metric+'_sd'
    if mean_col not in df.columns:
        raise KeyError(f'Missing {mean_col} in summary.csv')
    dimensions = sorted(df['dimension'].dropna().unique())
    fallback = plt.cm.coolwarm(np.linspace(0,1,len(dimensions)))
    for idx,d in enumerate(dimensions):
        sub=df[df['dimension']==d].sort_values(xcol)
        x=pd.to_numeric(sub[xcol],errors='coerce').to_numpy(dtype=float)
        y=pd.to_numeric(sub[mean_col],errors='coerce').to_numpy(dtype=float)
        sd=(pd.to_numeric(sub[sd_col],errors='coerce').to_numpy(dtype=float)
            if sd_col in sub else np.full(len(sub),np.nan))
        valid=np.isfinite(x)&np.isfinite(y)
        color=DIMENSION_COLORS.get(int(d),fallback[idx])
        ax.plot(x[valid],y[valid],'-o',color=color,alpha=LINE_ALPHA,
                linewidth=LINE_WIDTH,markersize=MARKER_SIZE,label=f'd={int(d)}',zorder=3)
        lower,upper=y-sd,y+sd
        if fraction:
            lower,upper=np.clip(lower,0,1),np.clip(upper,0,1)
        ax.fill_between(x,lower,upper,where=valid&np.isfinite(sd),
                        color=color,alpha=FILL_ALPHA,linewidth=0,zorder=2)
    ax.set_xlabel('Number of target memories $N$' if xcol=='memories' else r'Gaussian width $\sigma$')
    ax.set_xticks([0.1,0.3,0.5,0.7,0.9,1.0] if xcol=='sigma' else sorted(df[xcol].dropna().unique()))
    ax.set_ylabel(ylabel)
    #ax.set_title(title,pad=8,fontsize=11)
    # Panel letters are anchored to each axes, not the plotted data.
    ax.set_title(f'({panel})', loc='left', fontweight='bold', fontsize=13, pad=8)
    if fraction: ax.set_ylim(-.03,1.05)
    ax.grid(alpha=.18,linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10,length=3)
    if legend: ax.legend(frameon=False,ncol=3,loc='upper center',
                         bbox_to_anchor=(.5,-.28),fontsize=9,
                         columnspacing=.65,handlelength=1.25,handletextpad=.3)


def save(fig,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('.pdf','.png'):
        path=target.with_suffix(ext)
        fig.savefig(path,bbox_inches='tight',**({'dpi':300} if ext=='.png' else {}))
        print('Saved:',path)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--memory-csv',default='results/one_neuron_sigma_N_80_5seeds_03sigma/summary.csv')
    p.add_argument('--sigma-csv',default='results/one_neuron_sigma_sweep_N20_5seeds/summary.csv')
    p.add_argument('--sigma',type=float,default=.3)
    p.add_argument('--memories',type=int,default=20)
    p.add_argument('--out',default='results/multidimensional_plots')
    args=p.parse_args(); out=Path(args.out)
    memory_path=Path(args.memory_csv); sigma_path=Path(args.sigma_csv)
    if not memory_path.is_file(): raise FileNotFoundError(f'Memory-load sweep not found: {memory_path}')
    memory_df=pd.read_csv(memory_path)
    memory_df=memory_df[np.isclose(memory_df['sigma'],args.sigma)].copy()
    if memory_df.empty: raise ValueError(f'No memory-load rows at sigma={args.sigma}')
    if not sigma_path.is_file(): raise FileNotFoundError(f'Sigma sweep not found: {sigma_path}')
    sigma_df=pd.read_csv(sigma_path)
    sigma_df=sigma_df[sigma_df['memories']==args.memories].copy()
    if sigma_df.empty: raise ValueError(f'No sigma-sweep rows at N={args.memories}')
    specs=[
        (memory_df,'attractor_count','Attractor count','memories',rf'Attractor count ($\sigma={args.sigma:g}$)','a',False,'attractor_count_vs_memories'),
        (memory_df,'retrieval_accuracy','Retrieval accuracy','memories',rf'Retrieval accuracy ($\sigma={args.sigma:g}$)','b',True,'retrieval_accuracy_vs_memories'),
        (sigma_df,'retrieval_accuracy','Retrieval accuracy','sigma',rf'Retrieval accuracy ($N={args.memories}$)','c',True,'retrieval_accuracy_vs_sigma'),
    ]
    for df,metric,ylabel,xcol,title,panel,fraction,filename in specs:
        fig,ax=plt.subplots(figsize=(5,4.2))
        fig.subplots_adjust(left=.17,right=.97,bottom=.28,top=.91)
        draw(ax,df,metric,ylabel,xcol,title,panel,fraction)
        save(fig,out/filename)
    # Publication layout: three panels in one row, one shared legend.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    fig.subplots_adjust(left=.065, right=.99, bottom=.19, top=.91, wspace=.35)
    for ax, (df,metric,ylabel,xcol,title,panel,fraction,filename) in zip(axes, specs[:3]):
        draw(ax,df,metric,ylabel,xcol,title,panel,fraction,legend=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,.012),
               ncol=9, frameon=False, fontsize=9, columnspacing=.7,
               handlelength=1.2, handletextpad=.25)
    save(fig,out/'multidimensional_abc')

if __name__=='__main__': main()
