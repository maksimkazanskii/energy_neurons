#!/usr/bin/env python3
"""Experiment 2: final-checkpoint capacity/budget plots and reference cost table."""
import argparse
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REF=['identity','knn','rbf','local_rbf','hopfield_iter','ae','ae_replay','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
COMP=['knn','rbf','local_rbf','hopfield_iter','ae_replay','energy_mn']
LABEL=dict(zip(REF,['Identity','kNN','RBF','Local RBF','Hopfield','AE','AE-Replay','EN','EN-M','EN-N','EN-MN','EN-MN-NoHebb']))
STYLE={'identity':('#777777',':',''), 'knn':('#08306B','-','o'), 'rbf':('#2171B5','--','s'), 'local_rbf':('#2171B5','-','^'), 'hopfield_iter':('#6BAED6','-','v'), 'ae_replay':('#6A51A3','-','D'), 'energy_mn':('#E6550D','-','o')}
NS=[1000,2000,5000,10000]; BS=[64,128,256,512]
PAIRS=set(itertools.product([0,.5,1,1.5,2,3],[0,.5,.75,.9,.95]))
METRICS=['retrieval','forgetting','mse','storage_kib','update_ms','evaluation_ms']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.18,'grid.linewidth':.7})

def load(root,dataset,partial):
    rows=[]; missing=[]
    specs=[('reference',1000,256,REF)]+[(f'capacity_{n}',n,256,COMP+['identity']) for n in NS]+[(f'budget_{b*1024}',1000,b,COMP) for b in BS]
    for exp,n,b,models in specs:
        for model,seed in itertools.product(models,range(5)):
            path=root/exp/f'{model}_{seed}.csv'
            if not path.exists() and n==1000 and b==256: path=root/'reference'/path.name
            try:
                d=pd.read_csv(path); d=d[d.seen==n]
                if len(d)!=30 or set(zip(d.noise,d['mask']))!=PAIRS or not (d.model==model).all() or not (d.seed==seed).all(): raise ValueError('incomplete or inconsistent final checkpoint')
                cols=['retrieval','forgetting','mse','bytes','update_seconds','query_seconds','queries']
                if not np.isfinite(d[cols].to_numpy(dtype=float)).all() or (d[cols]<0).any().any() or (d[['retrieval','forgetting']]>1).any().any() or d.bytes.nunique()!=1 or d.bytes.max()>b*1024 or d.update_seconds.nunique()!=1 or (d.queries<=0).any(): raise ValueError('invalid metric, timing or storage')
                rows.append(dict(dataset=dataset,experiment=exp,n=n,budget_kib=b,model=model,seed=seed,retrieval=100*d.retrieval.mean(),forgetting=100*d.forgetting.mean(),mse=d.mse.mean(),storage_kib=d.bytes.iloc[0]/1024,update_ms=1000*d.update_seconds.iloc[0]/n,evaluation_ms=1000*d.query_seconds.sum()/d.queries.sum()))
            except (OSError,ValueError,KeyError,AttributeError) as e: missing.append(f'{dataset}: {exp}/{model}_{seed}: {e}')
    if missing:
        print('\n'.join(missing),flush=True)
        if not partial: raise SystemExit(f'{len(missing)} missing/invalid runs; use --allow-partial only for preliminary plots')
    return pd.DataFrame(rows),missing

def panel(ax,data,dataset,kind,metric,letter):
    xkey='n' if kind=='capacity' else 'budget_kib'; xs=NS if kind=='capacity' else BS
    subset=data[(data.dataset==dataset)&data.experiment.str.startswith(kind+'_')]
    for model in (['identity']+COMP if kind=='capacity' else COMP):
        g=subset[subset.model==model].groupby(xkey)[metric].agg(['mean','std']).reindex(xs)
        c,ls,m=STYLE[model]; y=g['mean'].to_numpy(); sd=g['std'].to_numpy(); lw=1.5 if model=='energy_mn' else 1.2
        ax.plot(xs,y,color=c,linestyle=ls,marker=m,markersize=2.5,linewidth=lw,alpha=.85,label=LABEL[model]); ax.fill_between(xs,np.clip(y-sd,0,100),np.clip(y+sd,0,100),color=c,alpha=.15,linewidth=0)
    ax.set_xscale('log',base=2 if kind=='budget' else 10); ax.set_xticks(xs, [str(x) for x in xs] if kind=='budget' else ['1k','2k','5k','10k']); ax.minorticks_off(); ax.set_xlabel('Storage budget (KiB)' if kind=='budget' else 'Memory load'); ax.set_ylabel('Retrieval accuracy (%)' if metric=='retrieval' else 'Forgetting (%)'); ax.set_ylim(bottom=0,top=100); ax.grid(True); ax.text(.02,.98,f'({letter})',transform=ax.transAxes,ha='left',va='top',fontweight='bold')

def legend(fig):
    handles=[Line2D([0],[0],color=STYLE[m][0],linestyle=STYLE[m][1],marker=STYLE[m][2],markersize=3,linewidth=1.4,label=LABEL[m]) for m in ['identity']+COMP]
    fig.legend(handles=handles,loc='lower center',ncol=7 if fig.get_figwidth()>8 else 4,frameon=False,bbox_to_anchor=(.5,.005))

def save(fig,out,name):
    for ext in ['pdf','png']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def table(data,out,partial):
    ref=data[data.experiment=='reference']; summary=ref.groupby(['dataset','model'])[METRICS].agg(['mean','std','count']); summary.to_csv(out/'table_efficiency.csv')
    lines=[r'\begin{table*}[t]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrrrrrr}',r'\toprule',r' & \multicolumn{3}{c}{Omniglot} & \multicolumn{3}{c}{CIFAR-100 tuned} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',r'Model & KiB & Update (ms) & Eval. (ms) & KiB & Update (ms) & Eval. (ms) \\',r'\midrule']
    for m in REF:
        cells=[LABEL[m]]
        for ds in ['Omniglot','CIFAR-100']:
            for k in ['storage_kib','update_ms','evaluation_ms']:
                if (ds,m) not in summary.index: cells.append('--'); continue
                v=summary.loc[(ds,m),k]; mean,sd,count=v['mean'],v['std'],int(v['count']); cells.append(f'${mean:.3f}\\pm{sd:.3f}$' if count>1 else f'${mean:.3f}$ (1 seed)')
        lines.append(' & '.join(cells)+r' \\')
        if m=='identity' or m=='ae_replay': lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Persistent storage and computational costs at $N=1000$, $B=256$~KiB. Update time is per acquired observation; evaluation time is per query across all 30 corruption conditions at the final checkpoint and includes gallery matching and metric computation. Values are mean $\pm$ sample standard deviation across seeds.'+(' Preliminary: some runs are missing.' if partial else ' Five seeds per model.')+'}',r'\label{tab:memory_efficiency}',r'\end{table*}']
    (out/'table_efficiency.tex').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--omniglot',type=Path,default=Path('results/omniglot/suite')); p.add_argument('--cifar-tuned',type=Path,default=Path('results/article/cifar100_tuned_full')); p.add_argument('--out',type=Path,default=Path('results/article/last_experiment_results')); p.add_argument('--allow-partial',action='store_true'); a=p.parse_args()
    frames=[]; missing=[]
    for root,ds in [(a.omniglot,'Omniglot'),(a.cifar_tuned,'CIFAR-100')]:
        d,m=load(root,ds,a.allow_partial); frames.append(d); missing.extend(m)
    data=pd.concat(frames,ignore_index=True)
    if data.empty: raise SystemExit('No valid runs')
    out=a.out; out.mkdir(parents=True,exist_ok=True); (out/'capacity_missing.txt').write_text('\n'.join(missing)); data.to_csv(out/'capacity_per_seed.csv',index=False); data.groupby(['dataset','experiment','n','budget_kib','model'])[METRICS].agg(['mean','std','count']).to_csv(out/'capacity_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(12,6.6)); specs=[('capacity','retrieval'),('budget','retrieval'),('capacity','forgetting')]
    for i,ds in enumerate(['Omniglot','CIFAR-100']):
        for j,(kind,metric) in enumerate(specs):
            letter=chr(97+3*i+j); panel(axes[i,j],data,ds,kind,metric,letter)
            single,ax=plt.subplots(figsize=(4.2,3.5)); panel(ax,data,ds,kind,metric,letter); legend(single); single.tight_layout(rect=(0,.13,1,1)); save(single,out,f'capacity_{letter}_{ds.lower().replace("-","")}_{kind}_{metric}')
    legend(fig); fig.tight_layout(rect=(0,.06,1,1)); save(fig,out,'capacity_combined'); table(data,out,bool(missing)); print(f'Wrote outputs to {out}; valid runs={len(data)}, missing={len(missing)}')
if __name__=='__main__': main()
