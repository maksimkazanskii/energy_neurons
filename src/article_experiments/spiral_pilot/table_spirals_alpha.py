#!/usr/bin/env python3
"""Aggregate Two Spirals E2 accuracy, with E1 references; no plots."""
import argparse
import csv
import statistics as st
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/article/spiral_alpha'))
    p.add_argument('--e1', type=Path, default=Path('results/article/spiral_experiments'))
    p.add_argument('--minima', type=int, default=4)
    p.add_argument('--seeds', type=int, default=10)
    a = p.parse_args()
    widths = [4, 6, 8, 10]
    alphas = [0., .1, .25, .5, .75, 1.]
    modes = ['fixed', 'hebbian']
    groups = {}

    def read(root, alpha, e1=False):
        for f in sorted(root.glob('seed_*/summary.csv')):
            with f.open() as stream:
                for r in csv.DictReader(stream):
                    try:
                        n, m, seed = map(int, (r['width'], r['minima_requested'], r['seed']))
                        mode = r['mode']
                        te = float(r['test_acc']) * 100
                    except (KeyError, ValueError, TypeError):
                        continue
                    if n not in widths or seed not in range(a.seeds):
                        continue
                    if mode == 'mlp' and e1:
                        key = (n, 'mlp', 0.)
                    elif mode in modes and m == a.minima:
                        key = (n, mode, alpha)
                    else:
                        continue
                    g = groups.setdefault(key, {})
                    if seed in g:
                        raise ValueError(f'Duplicate {key}, seed {seed}: {f}')
                    g[seed] = te

    read(a.e1, .5, True)
    for d in sorted(a.root.glob('alpha_*')):
        if d.is_dir():
            try:
                alpha = float(d.name.split('_', 1)[1])
            except ValueError:
                continue
            if alpha in alphas and alpha not in (0., .5):
                read(d, alpha)
    if not groups:
        raise SystemExit('No summary.csv results found')
    a.root.mkdir(parents=True, exist_ok=True)

    def stats(v):
        v = list(v)
        return (st.mean(v) if v else None, st.stdev(v) if len(v) > 1 else None)

    def get(n, mode, alpha):
        return groups.get((n, 'mlp', 0.) if alpha == 0 else (n, mode, alpha), {})

    def fmt(g, latex=False):
        if not g:
            return '--' if latex else '—'
        mean, sd = stats(g.values())
        s = f'{mean:.2f}'
        if sd is not None:
            s += (r' \pm ' if latex else ' ± ') + f'{sd:.2f}'
        if latex:
            s = '$' + s + '$'
        if len(g) != a.seeds:
            s += (r' $^{(' + str(len(g)) + ')}$') if latex else f' (n={len(g)})'
        return s

    header = ['alpha'] + [f'w{n}_{m}' for n in widths for m in modes]
    rows = [[f'{alpha:.2f}'] + [fmt(get(n,m,alpha)) for n in widths for m in modes] for alpha in alphas]
    md = '\n'.join(['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---']*len(header)) + ' |'] + ['| ' + ' | '.join(r) + ' |' for r in rows])
    note = f'Accuracy in percent, mean ± sample SD; expected n={a.seeds}. Partial cells show n. Alpha=0 is the E1 MLP reference, not a separately trained EN.'
    print(md + '\n\n' + note)
    (a.root/'comparison.md').write_text(md+'\n\n'+note+'\n')
    with (a.root/'accuracy_table.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    with (a.root/'comparison.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['width','mode','alpha','n','test_mean','test_sd','n_paired_mlp','delta_mlp_mean','delta_mlp_sd','n_paired_fixed','delta_fixed_mean','delta_fixed_sd','source'])
        for alpha in alphas:
            for n in widths:
                for mode in (['mlp'] if alpha == 0 else modes):
                    g = get(n,mode,alpha); base = get(n,'mlp',0.); fixed = get(n,'fixed',alpha)
                    dm = [v-base[s] for s,v in g.items() if s in base]
                    df = [v-fixed[s] for s,v in g.items() if s in fixed] if mode == 'hebbian' else []
                    w.writerow([n,mode,alpha,len(g),*stats(g.values()),len(dm),*stats(dm),len(df),*stats(df),'E1' if alpha in (0.,.5) else 'E2'])
    lines = [r'\begin{table*}[t]',r'\centering',r'\caption{Effect of energy coupling $\alpha$ on Two Spirals test accuracy (\%) with '+str(a.minima)+r' initial Gaussian components per neuron. Mean $\pm$ sample standard deviation. The $\alpha=0$ row reports the MLP reference. Incomplete cells indicate the number of available seeds in parentheses.}',r'\label{tab:spirals_alpha}',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{c*{8}{c}}',r'\toprule', ' & '+' & '.join(r'\multicolumn{2}{c}{Width '+str(n)+'}' for n in widths)+r' \\', ' '.join(r'\cmidrule(lr){'+str(2+2*i)+'-'+str(3+2*i)+'}' for i in range(4)),r'$\alpha$ & '+' & '.join(['Fixed','Hebbian']*4)+r' \\',r'\midrule']
    for alpha in alphas:
        lines.append(' & '.join([f'{alpha:.2f}']+[fmt(get(n,m,alpha),True) for n in widths for m in modes])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (a.root/'accuracy_table.tex').write_text('\n'.join(lines)+'\n')
    missing = [(n,m,alpha,len(get(n,m,alpha))) for alpha in alphas for n in widths for m in (['mlp'] if alpha==0 else modes) if len(get(n,m,alpha)) != a.seeds]
    print(f'\nIncomplete configurations: {len(missing)}')
    for item in missing:
        print(f'  width={item[0]} mode={item[1]} alpha={item[2]} n={item[3]}/{a.seeds}')

if __name__ == '__main__':
    main()
