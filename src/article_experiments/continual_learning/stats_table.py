#!/usr/bin/env python3
"""Aggregate fixed/adaptive continual-memory experiments into CSV and LaTeX.

Run from project root:
  python plot_continual_stats_table.py
  python plot_continual_stats_table.py --out results/article/continual_table

Requires stages.csv and per_memory.csv for each configuration. No training.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

STAGE_METRICS = {
    'allocated_gaussians': ('M', 1.0),
    'exclusive_total': ('Exclusive', 1.0),
    'old_retrieval': ('Old retrieval (%)', 100.0),
    'new_retrieval': ('New retrieval (%)', 100.0),
    'total_retrieval': ('Total retrieval (%)', 100.0),
    'old_retrieval_change': ('Old retrieval change (pp)', 100.0),
}
EXTRA_METRICS = {
    'old_survival_pct': 'Old minima survived (%)',
    'old_cues_pct': 'Old cues retained (%)',
    'drift': 'Attractor drift',
}

def load(path, required):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}')
    df = pd.read_csv(path)
    absent = set(required) - set(df.columns)
    if absent:
        raise ValueError(f'{path} lacks columns {sorted(absent)}')
    for c in required:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def summarize(vals):
    x = pd.to_numeric(pd.Series(vals), errors='coerce').to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return (float(x.mean()) if len(x) else np.nan,
            float(x.std(ddof=1)) if len(x) > 1 else np.nan,
            len(x))

def aggregate_config(folder, label, task, rho):
    keys = ['seed','dimension','rho','task']
    stage = load(folder / 'stages.csv', keys + list(STAGE_METRICS) +
                 ['old_minima_survived','old_cues_retained'])
    memory = load(folder / 'per_memory.csv', keys +
                  ['group','is_old','old_minimum_survived','old_minimum_drift','old_cue_retained'])
    stage = stage[np.isclose(stage.rho, rho) & stage.task.eq(task)].copy()
    memory = memory[np.isclose(memory.rho, rho) & memory.task.eq(task)].copy()
    stage = stage.drop_duplicates(keys, keep='last')
    memory = memory.drop_duplicates(keys + ['group'], keep='last')
    if stage.empty:
        print(f'WARNING: no completed task {task} for {label}')
        return []
    # Only observed old memories with a previously recorded attractor are eligible
    # for the transition-survival and cue-retention metrics.
    old = memory[memory.is_old.eq(1)].copy()
    # The stage counts are sums over eligible prior attractors. Denominator
    # is the number of old rows with a finite old_minimum_survived value.
    by_run = {}
    for k, group in old.groupby(keys):
        eligible = group[np.isfinite(group.old_minimum_survived)]
        denom = len(eligible)
        surv = eligible.old_minimum_survived.sum() / denom * 100 if denom else np.nan
        cues = eligible.old_cue_retained.sum() / denom * 100 if denom else np.nan
        # Mean drift only over surviving old minima (matched attractors).
        surviving = eligible[eligible.old_minimum_survived.eq(1)]
        drift = float(surviving.old_minimum_drift.mean()) if len(surviving) else np.nan
        by_run[k] = dict(old_survival_pct=surv, old_cues_pct=cues,
                         drift=drift, n_old_eligible=denom,
                         n_old_surviving=len(surviving))
    results = []
    for dim, group in stage.groupby('dimension', sort=True):
        per_seed = []
        for _, r in group.iterrows():
            key = (r.seed, r.dimension, r.rho, r.task)
            extra = by_run.get(key, {})
            item = {metric: r[metric] * scale for metric, (_, scale) in STAGE_METRICS.items()}
            item.update({metric: extra.get(metric, np.nan) for metric in EXTRA_METRICS})
            item['seed'] = int(r.seed)
            item['n_old_eligible'] = extra.get('n_old_eligible', 0)
            per_seed.append(item)
        df = pd.DataFrame(per_seed)
        record = {'dimension': int(dim), 'configuration': label, 'n_seeds': len(df)}
        for metric in list(STAGE_METRICS) + list(EXTRA_METRICS):
            mean, sd, n = summarize(df[metric])
            record[metric + '_mean'] = mean
            record[metric + '_sd'] = sd
            record[metric + '_n'] = n
        results.append(record)
    return results

def fmt(row, metric, digits=1):
    mean, sd = row[metric+'_mean'], row[metric+'_sd']
    if not np.isfinite(mean):
        return '--'
    if not np.isfinite(sd):
        return f'{mean:.{digits}f}' + r'\,(n=1)'
    return f'{mean:.{digits}f}' + r' $\pm$ ' + f'{sd:.{digits}f}'

def latex_table(df, task, rho):
    metrics = ['allocated_gaussians','exclusive_total','old_retrieval',
               'new_retrieval','total_retrieval','old_retrieval_change',
               'old_survival_pct','old_cues_pct','drift']
    lines = [r'\begin{table*}[t]', r'\centering', r'\scriptsize',
             r'\setlength{\tabcolsep}{3pt}',
             r'\caption{Replay-free continual associative-memory learning after '
             +str(task)+r' sequential tasks ($\rho='+f'{rho:g}'+r'$). '
             r'Results are mean $\pm$ sample standard deviation across available seeds. '
             r'Old-minimum survival, old-cue retention, and attractor drift '
             r'are evaluated relative to the preceding task; their denominators '
             r'include only old memories with a recorded prior attractor. '
             r'Drift is averaged over surviving old minima. '
             r'The fixed and adaptive configurations differ in both Gaussian width '
             r'and allocation policy. Undefined quantities are shown as --.}',
             r'\label{tab:continual_memory}',
             r'\resizebox{\textwidth}{!}{%',
             r'\begin{tabular}{@{}clccccccccc@{}}', r'\toprule',
             r'$d$ & Schedule & $M$ & Exclusive & Old (\%) & New (\%) & Total (\%) & '
             r'$\Delta R_{\mathrm{old}}$ (pp) & Survived (\%) & Cues retained (\%) & Drift \\',
             r'\midrule']
    for dim in sorted(df.dimension.unique()):
        for config in ['Fixed','Adaptive']:
            subset = df[(df.dimension == dim) & (df.configuration == config)]
            if subset.empty:
                continue
            row = subset.iloc[0]
            entries = [str(dim) if config == 'Fixed' else '', config]
            entries += [fmt(row, metric, 3 if metric == 'drift' else 1) for metric in metrics]
            lines.append(' & '.join(entries) + r' \\')
        lines.append(r'\midrule')
    if lines[-1] == r'\midrule':
        lines.pop()
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixed',type=Path,default=Path('results/article/fixed_sigma_continual'))
    p.add_argument('--adaptive',type=Path,default=Path('results/article/adaptive_sigma_continual'))
    p.add_argument('--out',type=Path,default=Path('results/article/continual_table'))
    p.add_argument('--task',type=int,default=10)
    p.add_argument('--rho',type=float,default=.95)
    args=p.parse_args()
    records=(aggregate_config(args.fixed,'Fixed',args.task,args.rho)+
             aggregate_config(args.adaptive,'Adaptive',args.task,args.rho))
    if not records:
        raise ValueError('No completed runs found')
    df=pd.DataFrame(records)
    df['configuration']=pd.Categorical(df.configuration,categories=['Fixed','Adaptive'],ordered=True)
    df=df.sort_values(['dimension','configuration']).reset_index(drop=True)
    args.out.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.out/'continual_stats_numeric.csv',index=False)
    formatted=df[['dimension','configuration','n_seeds']].copy()
    for metric in list(STAGE_METRICS)+list(EXTRA_METRICS):
        formatted[metric]=df.apply(lambda r: fmt(r,metric,3 if metric=='drift' else 1),axis=1)
    formatted.to_csv(args.out/'continual_stats_formatted.csv',index=False)
    (args.out/'continual_stats_table.tex').write_text(latex_table(df,args.task,args.rho))
    print(formatted.to_string(index=False))
    print('\nSaved files to',args.out.resolve())
    print('NOTE: survival and drift describe adjacent-task transitions, not lifetime retention.')

if __name__=='__main__':
    main()
