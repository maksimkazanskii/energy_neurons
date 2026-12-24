#!/usr/bin/env python3
"""Combined EN ablation table from final reference CSVs (no reruns)."""
import argparse
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

MODELS = {
    'energy': ('EN','N','N','Y'),
    'energy_m': ('EN-M','Y','N','Y'),
    'energy_n': ('EN-N','N','Y','Y'),
    'energy_mn': ('EN-MN','Y','Y','Y'),
    'energy_mn_nohebb': ('EN-MN-NoHebb','Y','Y','N'),
}
PAIRS = set(itertools.product([0,.5,1,1.5,2,3],[0,.5,.75,.9,.95]))
CIFAR = 'CIFAR-100 embeddings'
CIFAR_PAIRS = set(itertools.product([0,.02,.025,.03,.04,.05],[0,.001,.0025,.005,.0075]))
REP = ['energy','energy_mn','energy_mn_nohebb']
N = 5000
COLS = ['retrieval','mse','bytes','update_seconds','query_seconds','queries']
METRICS = ['accuracy','mse','update_ms','eval_ms']

def load(root, dataset):
    rows = []
    for model, seed in itertools.product(MODELS if dataset != CIFAR else REP, range(5)):
        path = root/'reference'/f'{model}_{seed}.csv'
        d = pd.read_csv(path)
        d = d[d.seen == N]
        if (len(d) != 30 or set(zip(d.noise,d['mask'])) != (CIFAR_PAIRS if dataset == CIFAR else PAIRS)
                or not (d.model == model).all() or not (d.seed == seed).all()):
            raise ValueError(f'{path}: incomplete or inconsistent checkpoint')
        if (not np.isfinite(d[COLS].to_numpy(dtype=float)).all()
                or (d[COLS] < 0).any().any() or (d.retrieval > 1).any()
                or d.bytes.nunique() != 1 or d.bytes.max() > 262144
                or d.update_seconds.nunique() != 1
                or (d.queries <= 0).any()
                or d.update_seconds.iloc[0] <= 0 or d.query_seconds.sum() <= 0):
            raise ValueError(f'{path}: invalid metric, time, or budget')
        rows.append(dict(dataset=dataset, model=model, seed=seed, source=str(path),
                         accuracy=100*d.retrieval.mean(), mse=d.mse.mean(),
                         update_ms=1000*d.update_seconds.iloc[0]/N,
                         eval_ms=1000*d.query_seconds.sum()/d.queries.sum()))
    return pd.DataFrame(rows)

def summarize(data):
    rows=[]
    for ds in data.dataset.unique():
        subset=data[data.dataset==ds]
        base=subset[subset.model=='energy'].set_index('seed')[METRICS].sort_index()
        for model in (REP if ds == CIFAR else MODELS):
            cur=subset[subset.model==model].set_index('seed')[METRICS].sort_index()
            if len(cur)!=5 or not cur.index.equals(base.index):
                raise ValueError(f'{ds}/{model}: inconsistent seeds')
            delta=cur-base
            rows.append(dict(dataset=ds, model=model, n_seeds=len(cur),
                delta_acc=delta.accuracy.mean(), delta_acc_sd=delta.accuracy.std(ddof=1),
                delta_mse=delta.mse.mean(), delta_mse_sd=delta.mse.std(ddof=1),
                update_ratio=cur.update_ms.mean()/base.update_ms.mean(),
                eval_ratio=cur.eval_ms.mean()/base.eval_ms.mean(),
                **{f'{k}_mean':cur[k].mean() for k in METRICS},
                **{f'{k}_sd':cur[k].std(ddof=1) for k in METRICS}))
    return pd.DataFrame(rows)

def latex(summary):
    keys=['delta_acc','delta_mse','update_ratio','eval_ratio']
    lines=[r'\begin{table*}[t]',r'\centering',r'\scriptsize',
           r'\setlength{\tabcolsep}{3pt}',r'\renewcommand{\arraystretch}{1.15}',
           r'\begin{tabular}{lccc|rrrr|rrrr}',r'\toprule',
           r' & & & & \multicolumn{4}{c|}{Omniglot} & \multicolumn{4}{c}{CIFAR-100 embeddings} \\',
           r'\cmidrule(lr){5-8}\cmidrule(lr){9-12}',
           r'Model & Mask & Norm. & Hebb & $\Delta$Acc. $\uparrow$ & $\Delta$MSE $\downarrow$ & Update $\downarrow$ & Eval. $\downarrow$ & $\Delta$Rec. $\uparrow$ & $\Delta$MSE $\downarrow$ & Update $\downarrow$ & Eval. $\downarrow$ \\',
           r' & & & & (pp) & & ($\times$) & ($\times$) & (pp) & & ($\times$) & ($\times$) \\',
           r'\midrule']
    for model, flags in MODELS.items():
        cells=list(flags)
        for ds in ['Omniglot',CIFAR]:
            part=summary[summary.dataset==ds].set_index('model')
            if model not in part.index:
                cells.extend(['--']*4)
                continue
            for k,prec in zip(keys,[3,3,3,3]):
                # No bolding for ties introduced by rounding: rank raw means.
                value=part.loc[model,k]
                best=part[k].max() if k=='delta_acc' else part[k].min()
                s=f'{value:+.{prec}f}' if k.startswith('delta') and value!=0 else f'{value:.{prec}f}'
                cells.append('$'+(r'\mathbf{'+s+'}' if value==best else s)+'$')
        lines.append(' & '.join(cells)+r' \\')
        if model=='energy': lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Changes relative to EN at $N=5000$, $B=256$~KiB, $M=16$, and $T=8$. Y/N indicates enabled/disabled mechanisms. Acc. and Rec. denote instance retrieval accuracy and gallery-free recovery, respectively; changes are in percentage points; MSE changes are absolute. Update and evaluation times are ratios of mean runtimes relative to EN (lower is better). Accuracy and MSE are averaged over 30 corruption conditions within each seed; all comparisons use five matched seeds. Evaluation includes gallery matching only for Omniglot; encoder costs are excluded for CIFAR-100. Dashes denote redundant CIFAR-100 configurations: EN-M is equivalent to EN and EN-N to EN-MN because all embedding coordinates are observed. Timing ratios refer to the displayed implementations. Bold denotes the best mean per column. Configurations use independently tuned hyperparameters; comparisons are descriptive rather than controlled single-factor effects. Timing comparisons assume comparable execution conditions.}',
        r'\label{tab:mechanism_memory}',r'\end{table*}']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot',type=Path,default=Path('results/article/d4_full/omniglot'))
    p.add_argument('--cifar-tuned',type=Path,default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params'))
    p.add_argument('--out',type=Path,default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params/tables'))
    a=p.parse_args()
    data=pd.concat([load(a.omniglot,'Omniglot'),load(a.cifar_tuned,CIFAR)],ignore_index=True)
    summary=summarize(data)
    a.out.mkdir(parents=True,exist_ok=True)
    data.to_csv(a.out/'table_mechanism_relative_per_seed.csv',index=False)
    summary.to_csv(a.out/'table_mechanism_relative.csv',index=False)
    (a.out/'table_mechanism_relative.tex').write_text(latex(summary))
    print(summary[['dataset','model','delta_acc','delta_mse','update_ratio','eval_ratio']].round(3).to_string(index=False))
    print(f'Wrote table to {a.out}/table_mechanism_relative.tex; validated {len(data)} reference runs.')

if __name__=='__main__':
    main()
