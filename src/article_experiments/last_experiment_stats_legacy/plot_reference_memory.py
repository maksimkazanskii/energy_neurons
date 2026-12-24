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

MODELS=dict(identity='Identity',knn='kNN',rbf='RBF',local_rbf='Local RBF',hopfield_iter='Hopfield',ae='AE',ae_replay='AE-Replay',energy='EN',energy_m='EN-M',energy_n='EN-N',energy_mn='EN-MN',energy_mn_nohebb='EN-MN-NoHebb')
# Five approved colors; distinguish additional baselines by line style.
STYLE=dict(identity=('#08306b',':'),knn=('#08306b','-'),rbf=('#2171b5','--'),local_rbf=('#2171b5','-'),hopfield_iter=('#6baed6','-'),ae=('#6a51a3','--'),ae_replay=('#6a51a3','-'),energy=('#e6550d',':'),energy_m=('#e6550d','--'),energy_n=('#e6550d','-.'),energy_mn=('#e6550d','-'),energy_mn_nohebb=('#e6550d',(0,(10,4))))
MARKERS={'energy':'o','energy_m':'s','energy_n':'^','energy_mn':'o','energy_mn_nohebb':'D'}
LINE_ALPHA,FILL_ALPHA,LINE_WIDTH,MARKER_SIZE=.65,.15,1.2,2.5
NOISE=[0,.5,1,1.5,2,3]; MASK=[0,.5,.75,.9,.95]
METRICS=['retrieval','mse','forgetting']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def load(root,seeds,partial):
    frames=[]; missing=[]
    expected=set(itertools.product(NOISE,MASK))
    for model,seed in itertools.product(MODELS,seeds):
        path=root/'reference'/f'{model}_{seed}.csv'
        if not path.exists(): missing.append(str(path)); continue
        d=pd.read_csv(path); d=d[d.seen==1000].copy()
        if len(d)!=30 or set(zip(d.noise,d['mask']))!=expected or not d.model.eq(model).all() or not d.seed.eq(seed).all() or not np.isfinite(d[METRICS].to_numpy()).all():
            missing.append(f'{path} (invalid final checkpoint)'); continue
        frames.append(d)
    if missing:
        print('\n'.join('Missing: '+m for m in missing))
        if not partial: raise ValueError('Incomplete reference suite; use --allow-partial only for preliminary plots')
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
    names=list(groups); lines=[r'\begin{table*}[t]',r'\centering',r'\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{l'+'ccc'*len(names)+'}',r'\toprule', ' & '+' & '.join(r'\multicolumn{3}{c}{'+n+'}' for n in names)+r' \\', 'Model & '+' & '.join([r'Acc. $\uparrow$ & MSE $\downarrow$ & F. $\downarrow$']*len(names))+r' \\',r'\midrule']
    for model,label in MODELS.items():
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
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Final reference results averaged over 30 corruption conditions within each seed, then reported as mean $\pm$ standard deviation across seeds. Retrieval accuracy and forgetting are percentages. CIFAR-100 transfer uses Omniglot-selected hyperparameters; tuned uses CIFAR-100-selected hyperparameters.}',r'\label{tab:reference_memory}',r'\end{table*}']
    (out/'table_reference.tex').write_text('\n'.join(lines)+'\n')

def draw(ax,d,kind,title,panel,transfer=None):
    xkey='mask' if kind=='mask' else 'noise'; xs=MASK if kind=='mask' else NOISE
    for model,(color,ls) in STYLE.items():
        sub=d[d.model==model]; sub=sub[sub.noise.eq(0)] if kind=='mask' else sub[sub['mask'].eq(.75 if kind=='combined' else 0)]
        if sub.empty: continue
        g=sub.groupby(xkey).retrieval.agg(['mean','std']).reindex(xs); y=g['mean'].to_numpy()*100; sd=g['std'].to_numpy()*100
        ax.plot(xs,y,linestyle=ls,marker=MARKERS.get(model,'o'),color=color,alpha=LINE_ALPHA,linewidth=1.5 if model=='energy_mn' else LINE_WIDTH,markersize=MARKER_SIZE,label=MODELS[model],zorder=3)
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

def save(fig,path):
    for ext in ['pdf','png']: fig.savefig(path.with_suffix('.'+ext),bbox_inches='tight',dpi=300)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,required=True); p.add_argument('--cifar-tuned',type=Path,default=Path('results/article/cifar100_tuned_full')); p.add_argument('--cifar-transfer',type=Path,default=Path('results/article/cifar100')); p.add_argument('--out',type=Path,default=Path('results/article/reference_plots')); p.add_argument('--seeds',type=int,nargs='+',default=list(range(5))); p.add_argument('--allow-partial',action='store_true'); a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds): p.error('Duplicate seeds')
    a.out.mkdir(parents=True,exist_ok=True)
    groups={n:load(root,a.seeds,a.allow_partial) for n,root in [('Omniglot',a.omniglot),('CIFAR-100 tuned',a.cifar_tuned),('CIFAR-100 transfer',a.cifar_transfer)]}
    table(groups,a.out)
    fig,axes=plt.subplots(2,3,figsize=(15,8.4)); fig.subplots_adjust(bottom=.16,hspace=.38,wspace=.32)
    for i,(name,key) in enumerate([('Omniglot','omniglot'),('CIFAR-100 tuned','cifar100')]):
        for j,(kind,desc) in enumerate([('noise','Noise only'),('mask','Masking only'),('combined','Noise + 75% masking')]):
            panel=chr(97+i*3+j); title=f'{name}: {desc}'
            draw(axes[i,j],groups[name],kind,title,panel)
            single,ax=plt.subplots(figsize=(5,4.2)); draw(ax,groups[name],kind,title,panel); ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.22)); save(single,a.out/f'{key}_{kind}')

            # Additional CIFAR-100 noise panel for the main paper.
            if key == 'cifar100' and kind == 'noise':
                single_b, ax_b = plt.subplots(figsize=(5, 4.2))
                draw(ax_b, groups[name], kind, title, 'b')
                ax_b.legend(
                    frameon=False,
                    ncol=4,
                    loc='upper center',
                    bbox_to_anchor=(.5, -.22),
                )
                save(single_b, a.out/'cifar100_noise_b')

    legend_items={}
    for ax in axes.flat:
        handles,labels=ax.get_legend_handles_labels(); legend_items.update(zip(labels,handles))
    labels=[label for label in MODELS.values() if label in legend_items]; handles=[legend_items[label] for label in labels]
    fig.legend(handles,labels,loc='lower center',ncol=6,frameon=False); save(fig,a.out/'robustness_combined')
    print('Saved outputs to',a.out)
if __name__=='__main__': main()
