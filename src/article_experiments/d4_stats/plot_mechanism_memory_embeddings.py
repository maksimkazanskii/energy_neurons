#!/usr/bin/env python3
"""Experiment 3: mechanism sweeps for Omniglot and gallery-free CIFAR-100 embeddings."""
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
DATASETS=['Omniglot','CIFAR-100 embeddings']
EMBED_EN=['energy','energy_mn','energy_mn_nohebb']
EMBED_PAIRS=set(itertools.product([0,.02,.025,.03,.04,.05],[0,.001,.0025,.005,.0075]))

def panel_models(ds,kind):
    return (['local_rbf'] if kind=='units' else [])+['local_hopfield']+(EN if ds=='Omniglot' else EMBED_EN)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def load(a):
    rows=[]; missing=[]
    specs=[]
    for ds,root in zip(DATASETS,[a.omniglot,a.cifar_embeddings]):
        specs += [(ds,root,f'units_{x}',x,panel_models(ds,'units')) for x in UNITS]
        specs += [(ds,root,f'steps_{x}',x,panel_models(ds,'steps')) for x in STEPS]
    for ds,root,exp,x,models in specs:
        expected=PAIRS if ds=='Omniglot' else EMBED_PAIRS
        for model,seed in itertools.product(models,range(5)):
            path=root/exp/f'{model}_{seed}.csv'
            try:
                d=pd.read_csv(path); d=d[d.seen==5000]
                if len(d)!=30 or set(zip(d.noise,d['mask']))!=expected or not (d.model==model).all() or not (d.seed==seed).all():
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
    models=panel_models(ds,kind)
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
    ax.set_ylabel({'retrieval':'Retrieval accuracy (%)' if ds=='Omniglot' else 'Recovery rate (%)','mse':'Reconstruction MSE','forgetting':'Forgetting (%)','update_ms':'Acquisition time (ms/observation)','evaluation_ms':'Evaluation time (ms/query)'}[metric])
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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,default=Path('results/article/d4_full/omniglot'))
    p.add_argument('--cifar-embeddings',type=Path,default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params'))
    p.add_argument('--out',type=Path,default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params/figures'))
    a=p.parse_args()
    data,missing=load(a); out=a.out; out.mkdir(parents=True,exist_ok=True)
    (out/'mechanism_missing.txt').write_text('\n'.join(missing))
    if missing: raise SystemExit(f'{len(missing)} missing/invalid runs; see {out}/mechanism_missing.txt')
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

            legend(single,panel_models(ds,kind)); single.tight_layout(rect=(0,.20,1,1)); ax.set_title('', loc='left'); ax.set_title('', loc='center'); ax.set_title('', loc='right'); save(single,out,f'mechanism_{letter}_{ds.lower()}_{kind}_{metric}')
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

    legend(fig,['local_rbf','local_hopfield']+EN); save(fig,out,'mechanism_combined'); print(f'Wrote outputs to {out}; valid runs={len(data)}, missing={len(missing)}')
if __name__=='__main__': main()
