#!/usr/bin/env python3
"""Plot adaptive Gaussian memory experiments directly from N*/all_results.csv.
Keeps the palette and figure design of plot_multidimensional(5).py.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LINE_ALPHA, FILL_ALPHA, LINE_WIDTH, MARKER_SIZE = .65, .15, 2., 4.
DIMENSION_COLORS = {1:'#08306b',2:'#08519c',4:'#2171b5',8:'#6baed6',
                    16:'#bdd7e7',32:'#fdd0a2',64:'#fdae6b',128:'#e6550d',
                    256:'#a63603',512:'#6a51a3'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':9,
                     'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,
                     'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def load_raw(root, counts, rho):
    frames = []
    for n in counts:
        path = root / f"N{n}" / "all_results.csv"
        if not path.is_file():
            print(f"WARNING: Missing {path}; skipping N={n}")
            continue
        raw = pd.read_csv(path)
        needed = {'seed','dimension','memories','attractor_count','retrieval_accuracy'}
        missing = needed - set(raw.columns)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}; columns={list(raw.columns)}")
        for col in needed:
            raw[col] = pd.to_numeric(raw[col], errors='coerce')
        raw = raw[raw.memories.eq(n)]
        if 'rho' in raw.columns:
            raw['rho'] = pd.to_numeric(raw['rho'], errors='coerce')
            raw = raw[np.isclose(raw.rho, rho)]
        if raw.empty:
            print(f"WARNING: No N={n}, rho={rho} rows in {path}")
            continue
        if raw[['attractor_count','retrieval_accuracy']].notna().sum().min() == 0:
            raise ValueError(f"{path}: no valid metric values")
        print(f"Loaded {path}: {len(raw)} rows, "
              f"{raw.seed.nunique()} seeds, {raw.dimension.nunique()} dimensions")
        frames.append(raw)
    if not frames:
        raise FileNotFoundError(f"No usable N*/all_results.csv under {root}")
    raw = pd.concat(frames, ignore_index=True)
    duplicates = raw.duplicated(['memories','dimension','seed'])
    if duplicates.any():
        raise ValueError(f"Duplicate (N, dimension, seed) rows: {raw[duplicates].head()}")
    expected_dims = [1,2,4,8,16,32,64,128,256,512]
    for n in counts:
        for d in expected_dims:
            subset = raw[(raw.memories == n) & (raw.dimension == d)]
            if subset.seed.nunique() != 5:
                print(f'WARNING: N={n}, d={d}: {subset.seed.nunique()}/5 seeds; plot incomplete')
    summary = raw.groupby(['dimension','memories'], as_index=False).agg(
        attractor_count_mean=('attractor_count','mean'),
        attractor_count_sd=('attractor_count','std'),
        retrieval_accuracy_mean=('retrieval_accuracy','mean'),
        retrieval_accuracy_sd=('retrieval_accuracy','std'),
        n_seeds=('seed','nunique'))
    summary.to_csv(root / 'plot_summary_from_raw.csv', index=False)
    print("Saved validated summary:", root / 'plot_summary_from_raw.csv')
    return summary

def draw(ax, df, metric, ylabel, title, panel, counts, fraction=False, legend=True):
    dims = sorted(df.dimension.dropna().unique())
    fallback = plt.cm.coolwarm(np.linspace(0,1,len(dims)))
    for idx, d in enumerate(dims):
        sub = df[df.dimension.eq(d)].sort_values('memories')
        x = sub.memories.to_numpy(dtype=float)
        y = sub[f'{metric}_mean'].to_numpy(dtype=float)
        sd = sub[f'{metric}_sd'].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        if not valid.any():
            continue
        color = DIMENSION_COLORS.get(int(d),fallback[idx])
        ax.plot(x[valid],y[valid],'-o',color=color,alpha=LINE_ALPHA,
                linewidth=LINE_WIDTH,markersize=MARKER_SIZE,
                label=f'd={int(d)}',zorder=3)
        lo,hi=y-sd,y+sd
        if fraction:
            lo,hi=np.clip(lo,0,1),np.clip(hi,0,1)
        ax.fill_between(x,lo,hi,where=valid & np.isfinite(sd),
                        color=color,alpha=FILL_ALPHA,linewidth=0,zorder=2)
    ax.set_xlabel('Number of target memories $N$')
    ax.set_xticks(counts)
    ax.set_ylabel(ylabel)
    #ax.set_title(title,pad=8,fontsize=11)
    ax.set_title(f'({panel})',loc='left',fontweight='bold',fontsize=13,pad=8)
    if fraction: ax.set_ylim(-.03,1.05)
    else: ax.set_ylim(bottom=0)
    ax.grid(alpha=.18,linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10,length=3)
    if legend:
        ax.legend(frameon=False,ncol=5,loc='upper center',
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/article/adaptive_memory_sweep'))
    p.add_argument('--memories',default='10,20,40,80')
    p.add_argument('--rho',type=float,default=.95)
    p.add_argument('--out',type=Path,default=Path('results/article/adaptive_memory_sweep/plots'))
    a=p.parse_args()
    counts=[int(v.strip()) for v in a.memories.split(',') if v.strip()]
    data=load_raw(a.input,counts,a.rho)
    available=sorted(data.memories.unique())
    print('Available memory counts:',available)
    if len(available)==1:
        print('NOTE: Only one memory count is present; each dimension will show a point, '
              'not a multi-point curve. Add the other N folders for curves.')
    specs=[
        ('attractor_count','Attractor count','Attractor count (adaptive $\\sigma$)',
         'a',False,'adaptive_attractor_count_vs_memories'),
        ('retrieval_accuracy','Retrieval accuracy','Retrieval accuracy (adaptive $\\sigma$)',
         'b',True,'adaptive_retrieval_accuracy_vs_memories')]
    for metric,ylabel,title,panel,fraction,filename in specs:
        fig,ax=plt.subplots(figsize=(5,4.2))
        fig.subplots_adjust(left=.17,right=.97,bottom=.32,top=.91)
        draw(ax,data,metric,ylabel,title,panel,counts,fraction)
        save(fig,a.out/filename)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    fig.subplots_adjust(left=.085,right=.99,bottom=.20,top=.91,wspace=.35)
    for ax,(metric,ylabel,title,panel,fraction,_) in zip(axes,specs):
        draw(ax,data,metric,ylabel,title,panel,counts,fraction,legend=False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.012),
               ncol=10,frameon=False,fontsize=9,columnspacing=.7,
               handlelength=1.2,handletextpad=.25)
    save(fig,a.out/'adaptive_attractors_retrieval_horizontal')

if __name__=='__main__':
    main()
