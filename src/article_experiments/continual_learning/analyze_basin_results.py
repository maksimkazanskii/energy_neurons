#!/usr/bin/env python3
"""Analyze completed basin-of-attraction experiments; no training.

Usage:
 python -u src/article_experiments/continual_learning/analyze_basin_results.py \
   --input results/article/basin_attraction --expected-seeds 5

Reads basin_curves.csv and basin_per_run.csv. Recomputes run-level
metrics from curves, validates consistency, and writes analysis outputs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ['configuration', 'seed', 'dimension']
CONFIGS = ['Fixed', 'Adaptive']
EPS_DEFAULT = [0, .05, .1, .15, .2, .3, .4, .5, .75, 1.]
METRICS = ['n_clean_exclusive', 'clean_retrieval', 'auc_all',
           'auc_conditional', 'auc_old_conditional', 'auc_new_conditional',
           'epsilon50']

def fmt(x, digits=3):
    return '--' if not np.isfinite(x) else f'{x:.{digits}f}'

def pm(mean, sd, digits=3):
    return fmt(mean, digits) if not np.isfinite(sd) else f'{fmt(mean,digits)}\\pm{fmt(sd,digits)}'

def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 2 or not np.isfinite(y).all() or x[-1] <= x[0]:
        return np.nan
    return float(np.trapezoid(y, x) / (x[-1] - x[0])) if hasattr(np, 'trapezoid') else float(np.trapz(y, x) / (x[-1] - x[0]))

def crossing(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(y); x = x[ok]; y = y[ok]
    if not len(x): return np.nan
    if y[0] <= .5: return float(x[0])
    for i in range(1, len(x)):
        if y[i] <= .5 and y[i-1] > .5:
            return float(x[i-1] + (.5-y[i-1])*(x[i]-x[i-1])/(y[i]-y[i-1]))
    return np.nan

def mean_sd(s):
    v = pd.to_numeric(s, errors='coerce').to_numpy(float)
    v = v[np.isfinite(v)]
    return (float(v.mean()) if len(v) else np.nan,
            float(v.std(ddof=1)) if len(v)>1 else np.nan, len(v))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('results/article/basin_attraction'))
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--expected-seeds', type=int, default=5)
    p.add_argument('--expected-dims', default='4,8,16,32,64,128,256,512')
    p.add_argument('--plot', action='store_true', help='Also save a PDF/PNG figure of robustness curves')
    args = p.parse_args()
    out = args.output or args.input / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(args.input/'basin_curves.csv')
    runs_original = pd.read_csv(args.input/'basin_per_run.csv')
    for df in [curves, runs_original]:
        df['configuration'] = df['configuration'].astype(str).str.capitalize()
        df['dimension'] = pd.to_numeric(df['dimension']).astype(int)
        df['seed'] = pd.to_numeric(df['seed']).astype(int)
    required_curves = set(KEYS + ['epsilon', 'n_clean_exclusive', 'n_memories', 'directions',
         'retrieval_all', 'retrieval_conditional', 'old_retrieval_conditional',
         'new_retrieval_conditional'])
    missing = required_curves - set(curves.columns)
    if missing: raise ValueError(f'Missing curve columns: {sorted(missing)}')
    if curves.duplicated(KEYS+['epsilon']).any():
        raise ValueError('Duplicate config/seed/dimension/epsilon curve rows')
    if runs_original.duplicated(KEYS).any():
        raise ValueError('Duplicate config/seed/dimension per-run rows')
    warnings = []
    expected_dims = [int(s) for s in args.expected_dims.split(',')]
    recomputed = []
    for key, g in curves.groupby(KEYS):
        g = g.sort_values('epsilon')
        eps = g['epsilon'].to_numpy(float)
        if len(eps) != len(EPS_DEFAULT) or not np.allclose(eps, EPS_DEFAULT):
            warnings.append(f'{key}: epsilon grid differs from default: {eps.tolist()}')
        if g['n_memories'].nunique() != 1 or g['n_clean_exclusive'].nunique() != 1:
            warnings.append(f'{key}: memory counts vary across epsilon')
        if int(g['n_memories'].iloc[0]) != 50:
            warnings.append(f'{key}: n_memories != 50')
        if len(g) > 1 and not np.isclose(g['retrieval_all'].iloc[0], g['n_clean_exclusive'].iloc[0]/g['n_memories'].iloc[0], atol=1e-10):
            warnings.append(f'{key}: zero-noise retrieval differs from exclusive fraction')
        cond = g['retrieval_conditional'].to_numpy(float)
        all_ = g['retrieval_all'].to_numpy(float)
        if int(g['n_clean_exclusive'].iloc[0]) == 0 and np.isfinite(cond).any():
            warnings.append(f'{key}: conditional success should be undefined without exclusive memories')
        rises = np.diff(cond)
        if np.isfinite(rises).any() and np.any(rises > .025):
            warnings.append(f'{key}: conditional retrieval nonmonotonic (largest increase={np.nanmax(rises):.3f})')
        row = dict(zip(KEYS, key))
        row.update(n_clean_exclusive=int(g['n_clean_exclusive'].iloc[0]),
                   clean_retrieval=float(all_[0]),
                   n_directions=int(g['directions'].iloc[0]),
                   auc_all=auc(eps, all_), auc_conditional=auc(eps, cond),
                   auc_old_conditional=auc(eps, g['old_retrieval_conditional']),
                   auc_new_conditional=auc(eps, g['new_retrieval_conditional']),
                   epsilon50=crossing(eps, cond),
                   epsilon50_censored=int(np.isfinite(cond[-1]) and cond[-1]>.5),
                   max_conditional_increase=float(max(0, np.nanmax(rises))) if np.isfinite(rises).any() else np.nan)
        recomputed.append(row)
    runs = pd.DataFrame(recomputed)
    merged = runs.merge(runs_original, on=KEYS, how='outer', suffixes=('_calc','_saved'), indicator=True)
    if not (merged['_merge']=='both').all():
        warnings.append('per-run CSV and curves contain different run keys')
    for metric in ['n_clean_exclusive','clean_retrieval','auc_all','auc_conditional',
                   'auc_old_conditional','auc_new_conditional','epsilon50']:
        a = merged.get(metric+'_calc'); b = merged.get(metric+'_saved')
        if a is not None and b is not None:
            mask = ~(np.isclose(a.astype(float), b.astype(float), equal_nan=True, atol=1e-7))
            if mask.any(): warnings.append(f'{metric}: {int(mask.sum())} mismatches with saved per-run metrics')
    runs.to_csv(out/'basin_recomputed_per_run.csv', index=False)

    summary_rows = []
    for (d, cfg), g in runs.groupby(['dimension','configuration']):
        r = {'dimension':d, 'configuration':cfg, 'n_seeds':len(g),
             'n_epsilon50_censored':int(g['epsilon50_censored'].sum())}
        for m in METRICS:
            mu, sd, n = mean_sd(g[m]); r[m+'_mean']=mu; r[m+'_sd']=sd; r[m+'_n']=n
        summary_rows.append(r)
    summary = pd.DataFrame(summary_rows).sort_values(['dimension','configuration'])
    summary.to_csv(out/'basin_summary_verified.csv', index=False)

    # Seed-paired differences, with no false claim of significance from n=5.
    pairs = runs[runs.configuration=='Adaptive'].merge(
        runs[runs.configuration=='Fixed'], on=['dimension','seed'], suffixes=('_adaptive','_fixed'))
    paired_rows=[]
    for d,g in pairs.groupby('dimension'):
        row={'dimension':d,'n_pairs':len(g)}
        for m in METRICS:
            delta = g[m+'_adaptive'] - g[m+'_fixed']
            mu,sd,n = mean_sd(delta)
            row[m+'_delta_mean']=mu;row[m+'_delta_sd']=sd;row[m+'_n_pairs']=n
        paired_rows.append(row)
    paired=pd.DataFrame(paired_rows)
    paired.to_csv(out/'basin_paired_differences.csv',index=False)

    curve_summary = curves.groupby(['dimension','configuration','epsilon'],as_index=False).agg(
        n_seeds=('seed','nunique'),
        retrieval_all_mean=('retrieval_all','mean'),
        retrieval_all_sd=('retrieval_all','std'),
        retrieval_conditional_mean=('retrieval_conditional','mean'),
        retrieval_conditional_sd=('retrieval_conditional','std'),
        old_conditional_mean=('old_retrieval_conditional','mean'),
        new_conditional_mean=('new_retrieval_conditional','mean'))
    curve_summary.to_csv(out/'basin_curves_summary.csv', index=False)

    def stat(d,c,m, digits=3):
        a=summary[(summary.dimension==d)&(summary.configuration==c)]
        if a.empty: return '--'
        r=a.iloc[0]
        if r[m+'_n']==0:return '--'
        return '$'+pm(r[m+'_mean'],r[m+'_sd'],digits)+'$'
    def latex_table(metric_defs, label, caption):
        lines=[r'\begin{table*}[t]',r'\centering',r'\scriptsize',
               r'\caption{'+caption+'}',r'\label{'+label+'}',
               r'\resizebox{\textwidth}{!}{%',
               r'\begin{tabular}{@{}c'+'cc'*len(metric_defs)+r'@{}}',r'\toprule']
        lines.append('$d$ & '+' & '.join(r'\multicolumn{2}{c}{'+title+'}' for _,title,_ in metric_defs)+r' \\')
        lines.append(' & '+' & '.join(['Fixed & Adaptive']*len(metric_defs))+r' \\')
        lines.append(r'\midrule')
        for d in expected_dims:
            cells=[str(d)]
            for m,_,digits in metric_defs:
                cells.extend([stat(d,c,m,digits) for c in CONFIGS])
            lines.append(' & '.join(cells)+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}%',r'}',r'\end{table*}']
        return '\n'.join(lines)+'\n'
    primary=[('auc_all',r'Unconditional AUC',3),
             ('auc_conditional',r'Conditional AUC',3),
             ('epsilon50',r'$\epsilon_{50}$',3)]
    (out/'basin_table.tex').write_text(latex_table(primary,'tab:basin_robustness',
       'Directional basin robustness after ten replay-free tasks. Mean $\\pm$ sample standard deviation over five seeds. AUC is normalized over $\\epsilon\\in[0,1]$. Conditional metrics include only clean-exclusive memories; dashes indicate undefined values. $\\epsilon_{50}$ is the first downward crossing of 50\\% conditional retrieval.'),encoding='utf8')
    oldnew=[('auc_old_conditional',r'Old memories: conditional AUC',3),
            ('auc_new_conditional',r'Final-task memories: conditional AUC',3)]
    (out/'basin_old_new_table.tex').write_text(latex_table(oldnew,'tab:basin_old_new',
       'Conditional directional basin robustness for memories learned in tasks 1--9 (old) versus task 10 (new), averaged over five seeds.'),encoding='utf8')

    lines=['BASIN-OF-ATTRACTION CONTINUAL-LEARNING ANALYSIS','='*65,
           f'Curve rows: {len(curves)}',f'Completed runs: {len(runs)}',
           f'Expected: {len(expected_dims)*2*args.expected_seeds} runs',
           'Each run is one independent seed; no minima-level pseudoreplication.',
           '', 'COMPLETENESS','-'*65]
    for d in expected_dims:
        for cfg in CONFIGS:
            g=runs[(runs.dimension==d)&(runs.configuration==cfg)]
            seeds=sorted(g.seed.tolist())
            complete=(seeds==list(range(args.expected_seeds)))
            lines.append(f'd={d:3d} {cfg:8s}: {len(seeds)}/{args.expected_seeds} seeds={seeds} '+('COMPLETE' if complete else 'INCOMPLETE'))
    lines += ['', 'FIXED VS ADAPTIVE (MEAN ± SD OVER SEEDS)','-'*65]
    for d in expected_dims:
        lines.append(f'\nd={d}')
        for m in METRICS:
            lines.append(f'  {m}: Fixed={stat(d,"Fixed",m)} Adaptive={stat(d,"Adaptive",m)}')
        p=paired[paired.dimension==d]
        if not p.empty:
            r=p.iloc[0]
            for m in ['auc_all','auc_conditional','epsilon50']:
                lines.append(f'  paired Δ Adaptive−Fixed {m}: '+pm(r[m+'_delta_mean'],r[m+'_delta_sd'])+f' (n={int(r[m+"_n_pairs"])})')
    lines += ['', 'DIAGNOSTICS','-'*65,
              f'Warnings: {len(warnings)}']
    lines += ['  '+w for w in warnings]
    lines += ['', 'INTERPRETATION','-'*65,
              '1. Unconditional AUC combines clean memory capacity and perturbation robustness.',
              '2. Conditional AUC measures robustness only among clean-exclusive memories.',
              '3. No exclusive memories => conditional AUC and epsilon50 undefined (not zero).',
              '4. epsilon50 uses first downward crossing and may be unstable for nonmonotonic curves.',
              '5. Old = tasks 1-9; new = task 10. Old/new conditional AUC can have different survivor sets.',
              '6. This is directional perturbation recovery, not a measure of geometric basin volume.',
              '7. Configurations differ in BOTH sigma schedule and basis-allocation rule.',
              '8. Paired differences are descriptive; no inferential significance test is claimed.',
              '9. Inspect per-run and curves CSVs before interpreting surprising values.']
    (out/'basin_statistics.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if args.plot:
        import matplotlib.pyplot as plt
        for d in expected_dims:
            fig,ax=plt.subplots(figsize=(6,4))
            for cfg in CONFIGS:
                g=curve_summary[(curve_summary.dimension==d)&(curve_summary.configuration==cfg)]
                if g.empty: continue
                x=g.epsilon.to_numpy(float)
                y=g.retrieval_all_mean.to_numpy(float)
                sd=g.retrieval_all_sd.fillna(0).to_numpy(float)
                ax.plot(x,y,marker='o',label=cfg)
                ax.fill_between(x,np.clip(y-sd,0,1),np.clip(y+sd,0,1),alpha=.15)
            ax.set(xlabel=r'Normalized perturbation radius $\epsilon$',ylabel='Unconditional retrieval',ylim=(-.03,1.03),title=f'Basin robustness, d={d}')
            ax.legend(); fig.tight_layout()
            fig.savefig(out/f'basin_curves_d{d}.pdf');fig.savefig(out/f'basin_curves_d{d}.png',dpi=180)
            plt.close(fig)
    print('\n'.join(lines))
    print('\nSaved analysis to:',out.resolve())
    for f in sorted(out.iterdir()):print(' ',f.name)

if __name__=='__main__':
    main()
