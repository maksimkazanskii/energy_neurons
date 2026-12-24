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

MODELS=dict(identity='Identity',mean='Running Mean',knn='kNN',rbf='RBF',local_rbf='Local RBF',hopfield_iter='Hopfield',local_hopfield='Local Hopfield',fkm='FKM',ae='AE',ae_replay='AE-Replay',energy='EN',energy_m='EN-M',energy_n='EN-N',energy_mn='EN-MN',energy_mn_nohebb='EN-MN-NoHebb')
# Five approved colors; distinguish additional baselines by line style.
STYLE=dict(identity=('#000000',':'),mean=('#777777','--'),knn=('#08306b','-'),rbf=('#2171b5','--'),local_rbf=('#2171b5','-'),hopfield_iter=('#6baed6','-'),local_hopfield=('#6baed6','--'),fkm=('#2171b5','-.'),ae=('#6a51a3','--'),ae_replay=('#6a51a3','-'),energy=('#e6550d',':'),energy_m=('#e6550d','--'),energy_n=('#e6550d','-.'),energy_mn=('#e6550d','-'),energy_mn_nohebb=('#e6550d',(0,(10,4))))
NEW_MODELS={'local_hopfield','fkm'}
TUNED_OMNIGLOT={'knn','hopfield_iter','ae','ae_replay'}
MARKERS={'local_hopfield':'v','fkm':'P','energy':'o','energy_m':'s','energy_n':'^','energy_mn':'o','energy_mn_nohebb':'D'}
REF=list(MODELS)
LABEL=MODELS
STYLE={m:(c,ls,MARKERS.get(m,'o')) for m,(c,ls) in STYLE.items()}
EXTRA=[]
COMP=list(MODELS)
NS=[1000,2000,5000,10000]; BS=[64,128,256,512]
PAIRS=set(itertools.product([0,.5,1,1.5,2,3],[0,.5,.75,.9,.95]))
METRICS=['retrieval','forgetting','mse','storage_kib','update_ms','evaluation_ms']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.18,'grid.linewidth':.7})

def load(root,dataset):
    embedding=dataset!="Omniglot"
    pairs=set(itertools.product([0,.02,.025,.03,.04,.05],[0,.001,.0025,.005,.0075])) if embedding else PAIRS
    rows=[]; missing=[]
    comp=COMP
    specs=[('reference',5000,256,REF)]+[(f'capacity_{n}',n,256,comp) for n in NS]+[(f'budget_{b*1024}',5000,b,comp) for b in BS]
    for exp,n,b,models in specs:
        for model,seed in itertools.product(models,range(5)):
            if model=="mean" and not embedding: continue
            source=root
            path=source/exp/f'{model}_{seed}.csv'
            if n==5000 and b==256: path=source/'reference'/path.name
            try:
                d=pd.read_csv(path); d=d[d.seen==n]
                if len(d)!=30 or set(zip(d.noise,d['mask']))!=pairs or not (d.model==model).all() or not (d.seed==seed).all(): raise ValueError('incomplete or inconsistent final checkpoint')
                cols=['retrieval','forgetting','mse','bytes','update_seconds','query_seconds','queries']
                if not np.isfinite(d[cols].to_numpy(dtype=float)).all() or (d[cols]<0).any().any() or (d[['retrieval','forgetting']]>1).any().any() or d.bytes.nunique()!=1 or d.bytes.max()>b*1024 or d.update_seconds.nunique()!=1 or (d.queries<=0).any(): raise ValueError('invalid metric, timing or storage')
                rows.append(dict(dataset=dataset,experiment=exp,n=n,budget_kib=b,model=model,seed=seed,source=str(path),retrieval=100*d.retrieval.mean(),forgetting=100*d.forgetting.mean(),mse=d.mse.mean(),storage_kib=d.bytes.iloc[0]/1024,update_ms=1000*d.update_seconds.iloc[0]/n,evaluation_ms=1000*d.query_seconds.sum()/d.queries.sum()))
            except (OSError,ValueError,KeyError,AttributeError) as e: missing.append(f'{dataset}: {exp}/{model}_{seed}: {e}')
    if missing:
        print('\n'.join(missing),flush=True)
        raise SystemExit(f'{len(missing)} missing/invalid runs; use --allow-partial only for preliminary plots')
    return pd.DataFrame(rows),missing

def panel(ax,data,dataset,kind,metric,letter):
    xkey='n' if kind=='capacity' else 'budget_kib'; xs=NS if kind=='capacity' else BS
    subset=data[(data.dataset==dataset)&data.experiment.str.startswith(kind+'_')]
    for model in (COMP+EXTRA):
        g=subset[subset.model==model].groupby(xkey)[metric].agg(['mean','std']).reindex(xs)
        if g['mean'].isna().all(): continue
        c,ls,m=STYLE[model]; y=g['mean'].to_numpy(); sd=g['std'].to_numpy(); lw=1.8 if model in ('energy_mn','energy_mn_nohebb') else 1.2
        ax.plot(xs,y,color=c,linestyle=ls,marker=m,markersize=4 if model=='energy_mn_nohebb' else 2.5,markerfacecolor='none' if model=='energy_mn_nohebb' else c,markeredgewidth=1.0,linewidth=lw,alpha=.65,label=LABEL[model]); ax.fill_between(xs,np.clip(y-sd,0,100),np.clip(y+sd,0,100),color=c,alpha=.15,linewidth=0)
    ax.set_xscale('log',base=2 if kind=='budget' else 10); ax.set_xticks(xs, [str(x) for x in xs] if kind=='budget' else ['1k','2k','5k','10k']); ax.minorticks_off(); ax.set_xlabel('Storage budget (KiB)' if kind=='budget' else 'Number of acquired observations ($N$)'); ax.set_ylabel(('Retrieval accuracy (%)' if dataset=='Omniglot' else 'Recovery (%)') if metric=='retrieval' else 'Forgetting (%)'); ax.set_ylim(bottom=0,top=100); ax.grid(True); ax.set_title(f'({letter})',loc='left',fontweight='bold',fontsize=13,pad=8)

    # Keep the Identity control visible above overlapping model curves.
    for line in ax.get_lines():
        if line.get_label() == 'Identity':
            line.set_zorder(10)
            line.set_linewidth(1.8)
            line.set_alpha(1.0)


def legend(fig):
    handles=[Line2D([0],[0],color=STYLE[m][0],linestyle=STYLE[m][1],marker=STYLE[m][2],markersize=4 if m=='energy_mn_nohebb' else 3,markerfacecolor='none' if m=='energy_mn_nohebb' else STYLE[m][0],linewidth=1.4,label=LABEL[m]) for m in COMP+EXTRA]
    fig.legend(handles=handles,loc='lower center',ncol=6 if fig.get_figwidth()>8 else 3,frameon=False,bbox_to_anchor=(.5,.005))

def save(fig,out,name):
    for ext in ['pdf','png']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    global COMP
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,default=Path('results/article/d4_full/omniglot'))
    p.add_argument('--cifar-embeddings',type=Path,default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params'))
    p.add_argument('--out',type=Path,default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params/figures'))
    p.add_argument('--selected',action='store_true')
    a=p.parse_args()
    frames=[]; missing=[]
    for root,ds in [(a.omniglot,'Omniglot'),(a.cifar_embeddings,'CIFAR-100 embeddings')]:
        d,m=load(root,ds); frames.append(d); missing.extend(m)
    data=pd.concat(frames,ignore_index=True)
    out=a.out; out.mkdir(parents=True,exist_ok=True)
    data.to_csv(out/'capacity_per_seed.csv',index=False)
    data.groupby(['dataset','experiment','n','budget_kib','model'])[METRICS].agg(['mean','std','count']).to_csv(out/'capacity_summary.csv')
    if a.selected:
        COMP = [
            m for m in COMP
            if m not in ('energy', 'energy_m', 'energy_n')
        ]

    suffix = '_selected' if a.selected else ''

    fig,axes=plt.subplots(2,3,figsize=(15,8.4)); specs=[('capacity','retrieval'),('budget','retrieval'),('capacity','forgetting')]
    for i,ds in enumerate(['Omniglot','CIFAR-100 embeddings']):
        for j,(kind,metric) in enumerate(specs):
            letter=chr(97+3*i+j); panel(axes[i,j],data,ds,kind,metric,letter)
            single,ax=plt.subplots(figsize=(4.2,3.5)); panel(ax,data,ds,kind,metric,letter); legend(single); single.tight_layout(rect=(0,.32,1,1)); ax.set_title('', loc='left'); ax.set_title('', loc='center'); ax.set_title('', loc='right'); save(single,out,f'capacity_{letter}_{ds.lower().replace("-","")}_{kind}_{metric}{suffix}')
    if missing: fig.suptitle('Preliminary: incomplete sweeps', fontsize=10)
    
    fig.subplots_adjust(
        left=.10,
        right=.98,
        top=.91,
        bottom=.16,
        hspace=.38,
        wspace=.32,
    )

    for i in range(2):
        for j in range(3):
            ax = axes[i, j]

            if j < 2:
                ax.set_ylim(0, 100 if i==1 else 60)
                ax.set_yticks(range(0, 101 if i==1 else 61, 10))
            else:
                ax.set_ylim(0, 100 if i==1 else 70)
                ax.set_yticks(range(0, 101 if i==1 else 71, 10))

            ax.set_axisbelow(True)

    headings = [
        'Memory capacity',
        'Storage budget',
        'Forgetting'
    ]

    for j, heading in enumerate(headings):
        pos = axes[0,j].get_position()
        fig.text(
            (pos.x0 + pos.x1)/2, .965,
            heading,
            ha='center', va='center',
            fontsize=12, fontweight='bold'
        )

    for i, dataset in enumerate(['Omniglot','CIFAR-100 embeddings']):
        pos = axes[i,0].get_position()
        fig.text(
            .018, (pos.y0 + pos.y1)/2,
            dataset,
            rotation=90,
            ha='center', va='center',
            fontsize=12, fontweight='bold'
        )

    legend(fig); save(fig,out,f'capacity_combined{suffix}'); print(f'Wrote outputs to {out}; valid runs={len(data)}, missing={len(missing)}')
if __name__=='__main__': main()
