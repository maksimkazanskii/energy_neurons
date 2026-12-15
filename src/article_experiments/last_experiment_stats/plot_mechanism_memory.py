#!/usr/bin/env python3
"""Experiment 3: mechanism sweeps and descriptive variant comparison."""
import argparse
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EN=['energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
MODELS=['identity','local_rbf']+EN
LABEL=dict(zip(MODELS,['Identity','Local RBF','EN','EN-M','EN-N','EN-MN','EN-MN-NoHebb']))
STYLE={
    'identity':         ('#777777', ':', ''),
    'local_rbf':        ('#2171B5', '-', '^'),
    'energy':           ('#FDAE6B', '--', 's'),
    'energy_m':         ('#FD8D3C', '-.', 'v'),
    'energy_n':         ('#A63603', '--', 'P'),
    'energy_mn':        ('#E6550D', '-', 'o'),
    'energy_mn_nohebb': ('#E6550D', (0,(5,2)), 'D'),
}
UNITS=[1,4,16,64]; STEPS=[1,4,8,16,32]
PAIRS=set(itertools.product([0,.5,1,1.5,2,3],[0,.5,.75,.9,.95]))
METRICS=['retrieval','mse','forgetting']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.18,'grid.linewidth':.7})

def load(a):
    rows=[]; missing=[]
    specs=[]
    for ds,root in [('Omniglot',a.omniglot),('CIFAR-100',a.cifar_tuned)]:
        specs.append((ds,root,'reference',0,['identity']+EN))
    specs += [('Omniglot',a.omniglot,f'units_{x}',x,['local_rbf']+EN) for x in UNITS]
    specs += [('Omniglot',a.omniglot,f'steps_{x}',x,EN) for x in STEPS]
    for ds,root,exp,x,models in specs:
        for model,seed in itertools.product(models,range(5)):
            path=root/exp/f'{model}_{seed}.csv'
            if not path.exists() and exp in ('units_16','steps_8'):
                path=root/'reference'/path.name
            try:
                d=pd.read_csv(path); d=d[d.seen==1000]
                if len(d)!=30 or set(zip(d.noise,d['mask']))!=PAIRS or not (d.model==model).all() or not (d.seed==seed).all():
                    raise ValueError('incomplete or inconsistent final checkpoint')
                cols=METRICS+['bytes']
                if not np.isfinite(d[cols].to_numpy(dtype=float)).all() or (d[cols]<0).any().any() or (d[['retrieval','forgetting']]>1).any().any() or d.bytes.nunique()!=1 or d.bytes.max()>262144:
                    raise ValueError('invalid metric or storage')
                rows.append(dict(dataset=ds,experiment=exp,x=x,model=model,seed=seed,source=str(path),retrieval=100*d.retrieval.mean(),mse=d.mse.mean(),forgetting=100*d.forgetting.mean(),storage_kib=d.bytes.iloc[0]/1024))
            except (OSError,ValueError,KeyError,AttributeError) as e:
                missing.append(f'{ds}: {exp}/{model}_{seed}: {e}')
    return pd.DataFrame(rows),missing

def panel(ax,data,kind,metric,letter):
    xs=UNITS if kind=='units' else STEPS
    models=['local_rbf']+EN if kind=='units' else EN
    subset=data[(data.dataset=='Omniglot')&data.experiment.str.startswith(kind+'_')]
    for model in models:
        g=subset[subset.model==model].groupby('x')[metric].agg(['mean','std']).reindex(xs)
        y=g['mean'].to_numpy(); sd=g['std'].to_numpy(); c,ls,m=STYLE[model]
        ax.plot(xs,y,color=c,linestyle=ls,marker=m,markersize=4,linewidth=1.5 if model=='energy_mn' else 1.2,alpha=.85)
        hi=np.clip(y+sd,0,100) if metric!='mse' else y+sd
        ax.fill_between(xs,np.maximum(y-sd,0),hi,color=c,alpha=.20,linewidth=0)
    ax.set_xscale('log',base=2); ax.set_xticks(xs,[str(x) for x in xs]); ax.minorticks_off()
    ax.set_xlabel('Number of neurons ($M$)' if kind=='units' else 'Relaxation steps ($T$)')
    ax.set_ylabel({'retrieval':'Retrieval accuracy (%)','mse':'Reconstruction MSE','forgetting':'Forgetting (%)'}[metric])
    if metric=='retrieval':
        ax.set_ylim(25,50)
        ax.set_yticks([25,30,35,40,45,50])
    elif metric=='forgetting':
        ax.set_ylim(5,11)
        ax.set_yticks([5,6,7,8,9,10,11])
    else:
        ax.set_ylim(.3,1.8)
        ax.set_yticks([.3,.6,.9,1.2,1.5,1.8])
    ax.grid(True); ax.text(.02,.98,f'({letter})',transform=ax.transAxes,ha='left',va='top',fontweight='bold')

def legend(fig,models):
    handles=[Line2D([0],[0],color=STYLE[m][0],linestyle=STYLE[m][1],marker=STYLE[m][2],markersize=3,linewidth=1.4,label=LABEL[m]) for m in models]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005))

def save(fig,out,name):
    for ext in ['pdf','png']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def table(data,out,partial):
    ref=data[data.experiment=='reference']; summary=ref.groupby(['dataset','model'])[METRICS].agg(['mean','std','count']); summary.to_csv(out/'table_mechanism.csv')
    lines=[r'\begin{table*}[t]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lccccccccc}',r'\toprule',r' & & & & \multicolumn{3}{c}{Omniglot} & \multicolumn{3}{c}{CIFAR-100 tuned} \\',r'\cmidrule(lr){5-7}\cmidrule(lr){8-10}',r'Model & Mask & Norm. & Hebb & Acc. (\%) & MSE & F (\%) & Acc. (\%) & MSE & F (\%) \\',r'\midrule']
    flags=[('Y','N','Y'),('N','Y','Y'),('Y','Y','Y'),('Y','Y','N')]
    for m,flag in zip(['identity']+EN,[('--','--','--'),('N','N','Y')]+flags):
        cells=[LABEL[m],*flag]
        for ds in ['Omniglot','CIFAR-100']:
            for k in METRICS:
                if (ds,m) not in summary.index: cells.append('--'); continue
                v=summary.loc[(ds,m),k]; prec=3 if k=='mse' else 2
                cells.append(f'${v["mean"]:.{prec}f}\\pm{v["std"]:.{prec}f}$' if v['count']>1 else f'${v["mean"]:.{prec}f}$ (1 seed)')
        lines.append(' & '.join(cells)+r' \\')
        if m=='identity': lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Descriptive comparison of Energy Neuron variants at $N=1000$, $B=256$~KiB, $M=16$, and $T=8$. Identity is a no-memory reference. Metrics are averaged across 30 corruption conditions within each seed; entries report mean $\pm$ sample standard deviation across seeds. CIFAR-100 variants may use different hyperparameters; this is not a controlled single-factor ablation.'+(' Preliminary: some runs are missing.' if partial else ' Five seeds per configuration.')+'}',r'\label{tab:mechanism_memory}',r'\end{table*}']
    (out/'table_mechanism.tex').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,default=Path('results/omniglot/suite')); p.add_argument('--cifar-tuned',type=Path,default=Path('results/article/cifar100_tuned_full')); p.add_argument('--out',type=Path,default=Path('results/article/last_experiment_results')); p.add_argument('--allow-partial',action='store_true'); a=p.parse_args()
    data,missing=load(a); out=a.out; out.mkdir(parents=True,exist_ok=True)
    (out/'mechanism_missing.txt').write_text('\n'.join(missing))
    if missing and not a.allow_partial: raise SystemExit(f'{len(missing)} missing/invalid runs; see {out}/mechanism_missing.txt')
    if data.empty: raise SystemExit('No valid runs')
    data.to_csv(out/'mechanism_per_seed.csv',index=False)
    data.groupby(['dataset','experiment','x','model'])[METRICS+['storage_kib']].agg(['mean','std','count']).to_csv(out/'mechanism_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(12,7.2))
    for i,kind in enumerate(['units','steps']):
        for j,metric in enumerate(METRICS):
            letter=chr(97+3*i+j); panel(axes[i,j],data,kind,metric,letter)
            single,ax=plt.subplots(figsize=(4.2,3.5)); panel(ax,data,kind,metric,letter)
            legend(single,(['local_rbf'] if kind=='units' else [])+EN); single.tight_layout(rect=(0,.20,1,1)); save(single,out,f'mechanism_{letter}_{kind}_{metric}')
    legend(fig,['local_rbf']+EN); fig.tight_layout(rect=(0,.10,1,1)); save(fig,out,'mechanism_combined'); table(data,out,bool(missing)); print(f'Wrote outputs to {out}; valid runs={len(data)}, missing={len(missing)}')
if __name__=='__main__': main()
