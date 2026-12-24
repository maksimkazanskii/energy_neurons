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

MODELS=dict(identity='Identity',knn='kNN',rbf='RBF',local_rbf='Local RBF',hopfield_iter='Hopfield',local_hopfield='Local Hopfield',fkm='FKM',ae='AE',ae_replay='AE-Replay',energy='EN',energy_m='EN-M',energy_n='EN-N',energy_mn='EN-MN',energy_mn_nohebb='EN-MN-NoHebb')
# Five approved colors; distinguish additional baselines by line style.
STYLE=dict(identity=('#08306b',':'),knn=('#08306b','-'),rbf=('#2171b5','--'),local_rbf=('#2171b5','-'),hopfield_iter=('#6baed6','-'),local_hopfield=('#6baed6','--'),fkm=('#2171b5','-.'),ae=('#6a51a3','--'),ae_replay=('#6a51a3','-'),energy=('#e6550d',':'),energy_m=('#e6550d','--'),energy_n=('#e6550d','-.'),energy_mn=('#e6550d','-'),energy_mn_nohebb=('#e6550d',(0,(5,3))))
NEW_MODELS={'local_hopfield','fkm'}
TUNED_OMNIGLOT={'knn','hopfield_iter','ae','ae_replay'}
MARKERS={'local_hopfield':'v','fkm':'P','energy':'o','energy_m':'s','energy_n':'^','energy_mn':'o','energy_mn_nohebb':'D'}
EN=['energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
LABEL=MODELS
STYLE={m:(c,ls,MARKERS.get(m,'o')) for m,(c,ls) in STYLE.items()}
UNITS=[1,4,16,64]; STEPS=[1,4,8,16,32]
PAIRS=set(itertools.product([0,.5,1,1.5,2,3],[0,.5,.75,.9,.95]))
METRICS=['retrieval','mse','forgetting']
PANELS=[('units','retrieval'),('steps','retrieval'),('steps','evaluation_ms')]
DATASETS=['Omniglot','CIFAR-100']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def load(a):
    rows=[]; missing=[]
    specs=[]
    for ds,root in [('Omniglot',a.omniglot),('CIFAR-100',a.cifar_tuned)]:
        specs.append((ds,root,'reference',0,['identity']+EN))
        specs += [(ds,root,f'units_{x}',x,['local_rbf','local_hopfield']+EN) for x in UNITS]
        specs += [(ds,root,f'steps_{x}',x,['local_hopfield']+EN) for x in STEPS]
    for ds,root,exp,x,models in specs:
        for model,seed in itertools.product(models,range(5)):
            if ds=='Omniglot':
                model_root=a.omniglot_new if model=='local_hopfield' else root
            elif exp=='reference':
                model_root=root
            else:
                model_root=a.cifar_new if model=='local_hopfield' else a.cifar_mechanism
            path=model_root/exp/f'{model}_{seed}.csv'
            try:
                d=pd.read_csv(path); d=d[d.seen==5000]
                if len(d)!=30 or set(zip(d.noise,d['mask']))!=PAIRS or not (d.model==model).all() or not (d.seed==seed).all():
                    raise ValueError('incomplete or inconsistent final checkpoint')
                cols=METRICS+['bytes','update_seconds','query_seconds','queries']
                if not np.isfinite(d[cols].to_numpy(dtype=float)).all() or (d[cols]<0).any().any() or (d[['retrieval','forgetting']]>1).any().any() or d.bytes.nunique()!=1 or d.bytes.max()>262144 or d.update_seconds.nunique()!=1 or (d.queries<=0).any():
                    raise ValueError('invalid metric or storage')
                rows.append(dict(dataset=ds,experiment=exp,x=x,model=model,seed=seed,source=str(path),retrieval=100*d.retrieval.mean(),mse=d.mse.mean(),forgetting=100*d.forgetting.mean(),storage_kib=d.bytes.iloc[0]/1024,update_ms=1000*d.update_seconds.iloc[0]/5000,evaluation_ms=1000*d.query_seconds.sum()/d.queries.sum()))
            except (OSError,ValueError,KeyError,AttributeError) as e:
                missing.append(f'{ds}: {exp}/{model}_{seed}: {e}')
    return pd.DataFrame(rows),missing

def panel(ax,data,ds,kind,metric,letter):
    xs=UNITS if kind=='units' else STEPS
    models=['local_rbf','local_hopfield']+EN if kind=='units' else ['local_hopfield']+EN
    subset=data[(data.dataset==ds)&data.experiment.str.startswith(kind+'_')]
    if subset.empty:
        ax.text(.5,.5,'No completed runs',transform=ax.transAxes,ha='center',va='center',color='gray')
    for model in models:
        g=subset[subset.model==model].groupby('x')[metric].agg(['mean','std']).reindex(xs)
        y=g['mean'].to_numpy(); sd=g['std'].to_numpy(); c,ls,m=STYLE[model]
        ax.plot(xs,y,color=c,linestyle=ls,marker=m,markersize=5 if model=='energy_mn_nohebb' else 4,markerfacecolor='none' if model=='energy_mn_nohebb' else c,linewidth=1.5 if model=='energy_mn' else 1.2,alpha=.9,zorder=4 if model=='energy_mn_nohebb' else 3)
        hi=np.clip(y+sd,0,100) if metric=='retrieval' else y+sd
        ax.fill_between(xs,np.maximum(y-sd,0),hi,color=c,alpha=.20,linewidth=0)
    ax.set_xscale('log',base=2); ax.set_xticks(xs,[str(x) for x in xs]); ax.minorticks_off()
    ax.set_xlabel('Number of local memory units ($M$)' if kind=='units' else 'Relaxation steps ($T$)')
    ax.set_ylabel({'retrieval':'Retrieval accuracy (%)','mse':'Reconstruction MSE','forgetting':'Forgetting (%)','update_ms':'Acquisition time (ms/observation)','evaluation_ms':'Evaluation time (ms/query)'}[metric])
    # Autoscale to all plotted means and uncertainty bands; never clip variants.
    ax.margins(y=.10)
    lo,hi=ax.get_ylim()
    ax.set_ylim(max(0,lo), min(100,hi) if metric=='retrieval' else hi)
    ax.grid(True, alpha=.18, linewidth=.7); ax.set_axisbelow(True); ax.set_title(f'({letter})',loc='left',fontweight='bold',fontsize=13,pad=8)

def legend(fig, models):
    handles = [
        Line2D(
            [0], [0],
            color=STYLE[m][0],
            linestyle=STYLE[m][1],
            marker=STYLE[m][2],
            markersize=4.5,
            markerfacecolor=(
                'none' if m == 'energy_mn_nohebb'
                else STYLE[m][0]
            ),
            markeredgewidth=1.0,
            linewidth=1.5,
            label=LABEL[m]
        )
        for m in models
    ]

    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=4 if fig.get_figwidth() > 8 else 3,
        frameon=False,
        bbox_to_anchor=(.5,.005),
        handlelength=4.0,
        handletextpad=.7,
        columnspacing=1.8,
        labelspacing=.6
    )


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
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Descriptive comparison of Energy Neuron variants at $N=5000$, $B=256$~KiB, $M=16$, and $T=8$. Identity is a no-memory reference. Metrics are averaged across 30 corruption conditions within each seed; entries report mean $\pm$ sample standard deviation across seeds. Variants are independently tuned on each dataset; this is not a controlled single-factor ablation.'+(' Preliminary: some runs are missing.' if partial else ' Five seeds per configuration.')+'}',r'\label{tab:mechanism_memory}',r'\end{table*}']
    (out/'table_mechanism.tex').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,default=Path('results/omniglot/suite')); p.add_argument('--cifar-tuned',type=Path,default=Path('results/article/cifar100_tuned_full')); p.add_argument('--omniglot-new',type=Path,default=Path('results/omniglot/new_baselines_tuned_v1')); p.add_argument('--out',type=Path,default=Path('results/article/last_experiment_results')); p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--cifar-mechanism',type=Path,default=Path('results/article/mechanism_ablations/cifar100'))
    p.add_argument('--cifar-new',type=Path,default=Path('results/article/mechanism_ablations/cifar100_local_hopfield'))
    a=p.parse_args()
    data,missing=load(a); out=a.out; out.mkdir(parents=True,exist_ok=True)
    (out/'mechanism_missing.txt').write_text('\n'.join(missing))
    if missing and not a.allow_partial: raise SystemExit(f'{len(missing)} missing/invalid runs; see {out}/mechanism_missing.txt')
    if data.empty: raise SystemExit('No valid runs')
    print(data.groupby(['dataset','experiment','model']).seed.nunique().to_string())
    data.to_csv(out/'mechanism_per_seed.csv',index=False)
    data.groupby(['dataset','experiment','x','model'])[METRICS+['storage_kib','update_ms','evaluation_ms']].agg(['mean','std','count']).to_csv(out/'mechanism_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(15,8.4))
    for i,ds in enumerate(DATASETS):
        for j,(kind,metric) in enumerate(PANELS):
            letter=chr(97+3*i+j); panel(axes[i,j],data,ds,kind,metric,letter)
            pass
            single,ax=plt.subplots(figsize=(5,4.2)); panel(ax,data,ds,kind,metric,letter)

            legend(single,(['local_rbf'] if kind=='units' else [])+['local_hopfield']+EN); single.tight_layout(rect=(0,.20,1,1)); ax.set_title('', loc='left'); ax.set_title('', loc='center'); ax.set_title('', loc='right'); save(single,out,f'mechanism_{letter}_{ds.lower()}_{kind}_{metric}')
    # Combined layout matching the robustness figure.
    fig.subplots_adjust(
        left=.10,
        right=.98,
        top=.91,
        bottom=.16,
        hspace=.38,
        wspace=.32,
    )

    headings = [
        'Memory units',
        'Relaxation depth',
        'Evaluation time',
    ]

    for j, heading in enumerate(headings):
        pos = axes[0, j].get_position()
        fig.text(
            (pos.x0 + pos.x1) / 2,
            .965,
            heading,
            ha='center',
            va='center',
            fontsize=12,
            fontweight='bold',
        )

    for i, dataset in enumerate(DATASETS):
        pos = axes[i, 0].get_position()
        fig.text(
            .018,
            (pos.y0 + pos.y1) / 2,
            dataset,
            rotation=90,
            ha='center',
            va='center',
            fontsize=12,
            fontweight='bold',
        )

    legend(fig,['local_rbf','local_hopfield']+EN); save(fig,out,'mechanism_combined'); table(data,out,bool(missing)); print(f'Wrote outputs to {out}; valid runs={len(data)}, missing={len(missing)}')
if __name__=='__main__': main()
