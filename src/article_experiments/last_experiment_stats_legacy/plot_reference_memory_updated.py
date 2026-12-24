#!/usr/bin/env python3
"""Reference experiment: three result groups, six robustness panels, LaTeX/CSV tables."""
import argparse
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS=dict(identity='Identity',knn='kNN',rbf='RBF',local_rbf='Local RBF',hopfield_iter='Hopfield',local_hopfield='Local Hopfield',fkm='FKM',ae='AE',ae_replay='AE-Replay',energy='EN',energy_m='EN-M',energy_n='EN-N',energy_mn='EN-MN',energy_mn_nohebb='EN-MN-NoHebb')
# Five approved colors; distinguish additional baselines by line style.
STYLE=dict(identity=('#000000',':'),knn=('#08306b','-'),rbf=('#2171b5','--'),local_rbf=('#2171b5','-'),hopfield_iter=('#6baed6','-'),local_hopfield=('#6baed6','--'),fkm=('#2171b5','-.'),ae=('#6a51a3','--'),ae_replay=('#6a51a3','-'),energy=('#e6550d',':'),energy_m=('#e6550d','--'),energy_n=('#e6550d','-.'),energy_mn=('#e6550d','-'),energy_mn_nohebb=('#e6550d',(0,(10,4))))
NEW_MODELS={'local_hopfield','fkm'}
TUNED_OMNIGLOT={'knn','hopfield_iter','ae','ae_replay'}
MARKERS={'local_hopfield':'v','fkm':'P','energy':'o','energy_m':'s','energy_n':'^','energy_mn':'o','energy_mn_nohebb':'D'}
LINE_ALPHA,FILL_ALPHA,LINE_WIDTH,MARKER_SIZE=.65,.15,1.2,2.5
NOISE=[0,.5,1,1.5,2,3]; MASK=[0,.5,.75,.9,.95]
METRICS=['retrieval','mse','forgetting']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def load(root,seeds,partial,new_root,omniglot_tuned=None):
    frames=[]; missing=[]
    expected=set(itertools.product(NOISE,MASK))
    for model,seed in itertools.product(MODELS,seeds):
        # Explicit source routing: never substitute transfer or untuned results.
        source = (new_root if model in NEW_MODELS else
                  omniglot_tuned if omniglot_tuned is not None and model in TUNED_OMNIGLOT
                  else root)
        path=source/'reference'/f'{model}_{seed}.csv'
        try:
            d=pd.read_csv(path); d=d[d.seen==5000].copy()
            if (len(d)!=30 or set(zip(d.noise,d['mask']))!=expected
                    or not d.model.eq(model).all() or not d.seed.eq(seed).all()
                    or not np.isfinite(d[METRICS].to_numpy(dtype=float)).all()
                    or (d[METRICS]<0).any().any()
                    or (d[['retrieval','forgetting']]>1).any().any()):
                raise ValueError('invalid final checkpoint')
            if 'bytes' in d and ((d.bytes<0).any() or (d.bytes>262144).any() or not np.isfinite(d.bytes).all()):
                raise ValueError('invalid storage accounting')
            d['source']=str(path)
        except (OSError,ValueError,KeyError,AttributeError) as e:
            missing.append(f'{path} ({e})'); continue
        frames.append(d)
    if missing:
        print('\n'.join('Missing: '+m for m in missing))
        if not partial: raise ValueError('Incomplete reference suite; check result roots (use --allow-partial only for preliminary plots)')
    if not frames: raise ValueError(f'No valid reference runs in {root}')
    return pd.concat(frames,ignore_index=True)

def table(groups,out):
    rows=[]
    for group,d in groups.items():
        per=d.groupby(['model','seed'])[METRICS].mean()
        for model in MODELS:
            if model not in per.index.get_level_values(0): continue
            v=per.loc[model]; row=dict(group=group,model=model,n=len(v))
            for m in METRICS:
                scale=100 if m!='mse' else 1
                row[m+'_mean']=v[m].mean()*scale; row[m+'_std']=v[m].std()*scale
            rows.append(row)
    s=pd.DataFrame(rows); s.to_csv(out/'table_reference.csv',index=False)
    names=list(groups); lines=[r'\begin{table*}[t]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{2.5pt}',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{l'+'ccc'*len(names)+'}',r'\toprule', ' & '+' & '.join(r'\multicolumn{3}{c}{'+n+'}' for n in names)+r' \\', ' '.join(r'\cmidrule(lr){'+str(2+3*i)+'-'+str(4+3*i)+'}' for i in range(len(names))), 'Model & '+' & '.join([r'Acc. $\uparrow$ & MSE $\downarrow$ & F. $\downarrow$']*len(names))+r' \\',r'\midrule']
    for model,label in MODELS.items():
        if model=='energy': lines.append(r'\midrule')
        cells=[label]
        for group in names:
            g=s[s.group==group]; r=g[g.model==model]
            for m in METRICS:
                if r.empty: cells.append('--'); continue
                v=r.iloc[0]; mean=v[m+'_mean']; sd=v[m+'_std']; digits=3 if m=='mse' else 2
                cell=f'{mean:.{digits}f}'+(rf'\pm {sd:.{digits}f}' if np.isfinite(sd) else '')
                ranked=sorted(g[m+'_mean'].unique(),reverse=m=='retrieval')
                if mean==ranked[0]: cell=r'\mathbf{'+cell+'}'
                elif len(ranked)>1 and mean==ranked[1]: cell=r'\underline{'+cell+'}'
                cells.append('$'+cell+'$')
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Associative retrieval under fixed storage constraints ($N=5000$, $B=256$~KiB). Results are averaged over 30 corruption conditions within each seed and reported as mean $\pm$ standard deviation across evaluation seeds. Acc. denotes retrieval accuracy, MSE denotes mean squared reconstruction error, and F. denotes forgetting. Accuracy and forgetting are expressed as percentages. CIFAR-100 tuned uses dataset-specific hyperparameter selection, whereas CIFAR-100 transfer uses hyperparameters selected on Omniglot. Best and second-best means (ranked before rounding) are indicated in bold and underlined, respectively.}',r'\label{tab:reference_memory}',r'\end{table*}']
    (out/'table_reference.tex').write_text('\n'.join(lines)+'\n')

PLOT_EXCLUDE = set()

def draw(ax,d,kind,title,panel,transfer=None):
    xkey='mask' if kind=='mask' else 'noise'; xs=MASK if kind=='mask' else NOISE
    for model,(color,ls) in STYLE.items():
        if model in PLOT_EXCLUDE:
            continue
        sub=d[d.model==model]; sub=sub[sub.noise.eq(0)] if kind=='mask' else sub[sub['mask'].eq(.75 if kind=='combined' else 0)]
        if sub.empty: continue
        g=sub.groupby(xkey).retrieval.agg(['mean','std']).reindex(xs); y=g['mean'].to_numpy()*100; sd=g['std'].to_numpy()*100
        ax.plot(xs,y,linestyle=ls,marker=MARKERS.get(model,'o'),color=color,alpha=LINE_ALPHA,linewidth=1.8 if model in ('energy_mn','energy_mn_nohebb') else LINE_WIDTH,markersize=4.0 if model=='energy_mn_nohebb' else MARKER_SIZE,markerfacecolor='none' if model=='energy_mn_nohebb' else color,markeredgewidth=1.0,label=MODELS[model],zorder=3)
        ax.fill_between(xs,np.clip(y-sd,0,100),np.clip(y+sd,0,100),color=color,alpha=FILL_ALPHA,linewidth=0,zorder=2)
    ax.set(xlabel='Masking probability' if kind=='mask' else r'Noise standard deviation $\sigma$',ylabel='Retrieval accuracy (%)',xticks=xs,ylim=(-3,105))
    ax.set_title(f'({panel})',loc='left',fontweight='bold',fontsize=13,pad=8); ax.grid(alpha=.18,linewidth=.7); ax.set_axisbelow(True)
    if kind == "mask":
        # Logarithmic scale of the remaining observed fraction.
        ax.set_xscale('function', functions=(
            lambda x: -np.log10(1 - np.clip(x, 0, 0.999999)),
            lambda x: 1 - np.power(10.0, -np.asarray(x, dtype=float))
        ))
        ax.set_xticks(MASK)
        ax.set_xticklabels([f'{v:.2f}' for v in MASK])
        ax.set_xlim(0, 0.96)
        ax.tick_params(axis='x', labelrotation=0)

    # Keep the Identity control visible above overlapping model curves.
    for line in ax.get_lines():
        if line.get_label() == 'Identity':
            line.set_zorder(10)
            line.set_linewidth(1.8)
            line.set_alpha(1.0)


def save(fig,path):
    for ext in ['pdf','png']: fig.savefig(path.with_suffix('.'+ext),bbox_inches='tight',dpi=300)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,required=True,help='Original Omniglot reference root (contains reference/)')
    p.add_argument('--omniglot-tuned',type=Path,help='Optional separate root for the four tuned original Omniglot baselines')
    p.add_argument('--cifar-tuned',type=Path,default=Path('results/article/cifar100_tuned_full'))
    p.add_argument('--cifar-transfer',type=Path,default=Path('results/article/cifar100'))
    p.add_argument('--omniglot-new',type=Path,default=Path('results/omniglot/new_baselines_tuned_v1'))
    p.add_argument('--cifar-tuned-new',type=Path,default=Path('results/article/cifar100_new_baselines_tuned_full'))
    p.add_argument('--cifar-transfer-new',type=Path,default=Path('results/article/cifar100_new_baselines_transfer'))
    p.add_argument('--out',type=Path,default=Path('results/article/reference_plots_14models'))
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(5)))
    p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--table-only',action='store_true',help='Generate the tables without drawing figures')
    p.add_argument(
        '--selected',
        action='store_true',
        help='Show only EN-MN and EN-MN-NoHebb among EN variants'
    )
    a=p.parse_args()

    if a.selected:
        PLOT_EXCLUDE.update([
            'energy',
            'energy_m',
            'energy_n',
        ])
    if len(set(a.seeds))!=len(a.seeds): p.error('Duplicate seeds')
    if a.cifar_tuned.resolve()==a.cifar_transfer.resolve() or a.cifar_tuned_new.resolve()==a.cifar_transfer_new.resolve():
        p.error('Tuned and transfer roots must be different')
    a.out.mkdir(parents=True,exist_ok=True)
    groups={
        'Omniglot':load(a.omniglot,a.seeds,a.allow_partial,a.omniglot_new,a.omniglot_tuned),
        'CIFAR-100 tuned':load(a.cifar_tuned,a.seeds,a.allow_partial,a.cifar_tuned_new),
        'CIFAR-100 transfer':load(a.cifar_transfer,a.seeds,a.allow_partial,a.cifar_transfer_new),
    }
    sources=[]
    for group,d in groups.items():
        v=d[['model','seed','source']].drop_duplicates().copy(); v.insert(0,'group',group); sources.append(v)
        print(f'{group}: {len(v)} of {len(MODELS)*len(a.seeds)} reference runs')
    pd.concat(sources,ignore_index=True).to_csv(a.out/'reference_sources.csv',index=False)
    table(groups,a.out)
    if a.table_only:
        print('Saved tables to',a.out); return
    fig,axes=plt.subplots(2,3,figsize=(15,8.4)); fig.subplots_adjust(left=.10,right=.98,top=.91,bottom=.16,hspace=.38,wspace=.32)
    for i,(name,key) in enumerate([('Omniglot','omniglot'),('CIFAR-100 tuned','cifar100')]):
        for j,(kind,desc) in enumerate([('noise','Noise only'),('mask','Masking only'),('combined','Noise + 75% masking')]):
            panel=chr(97+i*3+j); title=f'{name}: {desc}'
            draw(axes[i,j],groups[name],kind,title,panel)
            single,ax=plt.subplots(figsize=(5,4.2)); draw(ax,groups[name],kind,title,panel); ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.22)); ax.set_title('', loc='left'); ax.set_title('', loc='center'); ax.set_title('', loc='right'); save(single,a.out/f'{key}_{kind}')
    column_titles = [
        'Gaussian noise',
        'Masking',
        'Noise + 75% masking'
    ]

    for j, heading in enumerate(column_titles):
        pos = axes[0, j].get_position()
        fig.text(
            (pos.x0 + pos.x1) / 2, .965,
            heading,
            ha='center', va='center',
            fontsize=12, fontweight='semibold'
        )

    for i, dataset in enumerate(['Omniglot', 'CIFAR-100']):
        pos = axes[i, 0].get_position()
        fig.text(
            .018, (pos.y0 + pos.y1) / 2,
            dataset,
            rotation=90,
            ha='center', va='center',
            fontsize=12, fontweight='semibold'
        )

    legend_items={}
    for ax in axes.flat:
        handles,labels=ax.get_legend_handles_labels(); legend_items.update(zip(labels,handles))
    labels=[label for label in MODELS.values() if label in legend_items]; handles=[legend_items[label] for label in labels]
    fig.legend(handles,labels,loc='lower center',ncol=6,frameon=False); save(
        fig,
        a.out / (
            'robustness_combined_selected'
            if a.selected
            else 'robustness_combined'
        )
    )
    print('Saved outputs to',a.out)
if __name__=='__main__': main()
