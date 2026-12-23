#!/usr/bin/env python3
"""Variance-matched retrieval: three panels and a combined figure."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

COLORS = {'gaussian_control': '#2171B5', 'mixed': '#E6550D'}
LABELS = {'gaussian_control': 'Gaussian-only', 'mixed': 'Heterogeneous'}
FAMILIES = ['gaussian', 'laplace', 'student_t', 'skewed', 'uniform']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
 'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def panel(ax, letter):
    ax.set_title(f'({letter})', loc='left', fontweight='bold', fontsize=13, pad=8)

def save(fig, out, name):
    for ext in ('pdf','png'):
        fig.savefig(out/f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

def curve(ax, stats, x, xlabel, letter):
    for cond,color in COLORS.items():
        s=stats[stats.condition==cond].sort_values(x)
        xx=s[x].to_numpy(float); y=s['mean'].to_numpy(float)*100; sd=s['std'].to_numpy(float)*100
        ax.plot(xx,y,'-o',color=color,alpha=.85,lw=2,ms=4,label=LABELS[cond],zorder=3)
        ax.fill_between(xx,np.clip(y-sd,0,100),np.clip(y+sd,0,100),where=np.isfinite(sd),color=color,alpha=.15,linewidth=0,zorder=2)
    ticks=sorted(stats[x].unique())
    if x=='dimension':
        ax.set_xscale('log',base=2); ax.set_xticks(ticks,[str(int(t)) for t in ticks])
    else:
        ax.set_xticks(ticks,[f'{t:g}' for t in ticks]); ax.tick_params(axis='x',labelsize=9)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    ax.set(xlabel=xlabel,ylabel='Retrieval accuracy (%)',ylim=(0,105))
    ax.grid(alpha=.18,linewidth=.7); ax.set_axisbelow(True); panel(ax,letter)

def heatmap(fig, ax, mat, limit):
    cmap = LinearSegmentedColormap.from_list(
        "blue_gray_orange",
        ["#2171B5", "#D9D9D9", "#E6550D"],
        N=256,
    )
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    im=ax.imshow(mat.to_numpy(),origin='lower',aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
    ax.set_xticks(range(5),['Gaussian','Laplace','Student-t','Exponential','Uniform'],rotation=30,ha='right')
    ax.set_yticks(range(len(mat)),[str(d) for d in mat.index]); ax.set_ylabel('Representation dimension $d$'); ax.set_xlabel('Evaluation noise')
    ax.set_xticks(np.arange(-.5,5,1),minor=True); ax.set_yticks(np.arange(-.5,len(mat),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1); ax.tick_params(which='minor',bottom=False,left=False)
    for i in range(len(mat)):
        for j in range(5):
            v=mat.iloc[i,j]
            if np.isfinite(v):
                r,g,b,_=cmap(norm(v)); lum=.2126*r+.7152*g+.0722*b
                ax.text(j,i,f'{v:+.1f}',ha='center',va='center',fontsize=8,color='white' if lum<.48 else '#202020')
    fig.colorbar(im,ax=ax,label='Retrieval difference (pp)',fraction=.05,pad=.04)
    panel(ax,'c')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True); p.add_argument('--out',type=Path)
    a=p.parse_args(); df=pd.read_csv(a.input/'per_seed.csv')
    keys=['seed','dimension','condition','eval_mode','epsilon','test_family']
    missing=set(keys+['retrieval'])-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    sub=df[(df.eval_mode=='variance_matched') & df.condition.isin(COLORS)].copy()
    if sub.empty: raise ValueError('No variance-matched data')
    if sub.duplicated(keys).any(): raise ValueError('Duplicate evaluation rows')
    pairkeys=['seed','dimension','epsilon','test_family']
    paired=sub.pivot(index=pairkeys,columns='condition',values='retrieval').reindex(columns=list(COLORS)).dropna()
    if paired.empty: raise ValueError('No paired data')
    if len(paired)*2!=len(sub): print('WARNING: excluding unmatched rows')
    sub=paired.reset_index().melt(id_vars=pairkeys,value_vars=list(COLORS),var_name='condition',value_name='retrieval')
    out=a.out or a.input/'figures'; out.mkdir(parents=True,exist_ok=True)
    specs=[('dimension','Representation dimension $d$','a','01_retrieval_by_dimension'),('epsilon',r'Perturbation magnitude $\epsilon$','b','02_retrieval_by_epsilon')]
    all_stats=[]
    for x,xlabel,letter,name in specs:
        seed=sub.groupby(['seed','condition',x],as_index=False).retrieval.mean()
        stats=seed.groupby(['condition',x]).retrieval.agg(['mean','std','count']).reset_index()
        stats.to_csv(out/f'{name}.csv',index=False); all_stats.append(stats)
        fig,ax=plt.subplots(figsize=(5.8,4.2),layout='constrained'); curve(ax,stats,x,xlabel,letter); ax.legend(frameon=False); save(fig,out,name)
    delta=(paired['mixed']-paired['gaussian_control']).rename('delta').reset_index()
    seed=delta.groupby(['seed','dimension','test_family'],as_index=False).delta.mean()
    stats=seed.groupby(['dimension','test_family']).delta.agg(['mean','std','count']).reset_index()
    stats.to_csv(out/'03_paired_improvement.csv',index=False)
    mat=stats.pivot(index='dimension',columns='test_family',values='mean').reindex(columns=FAMILIES)*100
    # Symmetric data-dependent scale, rounded up to 5 percentage points.
    limit=max(5.,5*np.ceil(np.nanmax(np.abs(mat.to_numpy()))/5))
    fig,ax=plt.subplots(figsize=(5.8,4.2),layout='constrained'); heatmap(fig,ax,mat,limit); save(fig,out,'03_paired_improvement')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),gridspec_kw={'width_ratios':[1,1,1.25]})
    for ax,stats,(x,xlabel,letter,name) in zip(axes,all_stats,specs): curve(ax,stats,x,xlabel,letter)
    heatmap(fig,axes[2],mat,limit)
    handles=[Line2D([0],[0],color=c,marker='o',lw=2,ms=4,alpha=.85,label=LABELS[k]) for k,c in COLORS.items()]
    fig.tight_layout(rect=(0,.13,1,1),w_pad=2.2)
    left = axes[0].get_position().x0
    right = axes[1].get_position().x1
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,
               bbox_to_anchor=((left+right)/2,.025))
    save(fig,out,'04_combined')
    print(f'Saved three individual figures and combined figure to {out}')

if __name__=='__main__': main()
