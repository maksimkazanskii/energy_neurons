#!/usr/bin/env python3
"""Plot Two Spirals ablations from per-seed summary.csv files."""
import argparse
import csv
import json
import statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ALPHAS = (0., .1, .25, .5, .75, 1.)
STEPS = (1, 2, 4, 8, 16, 32, 64)
MODES = ('fixed', 'hebbian')

def read(folders, widths, seeds, minima, alpha, steps, modes):
    groups = {}
    for folder in dict.fromkeys(folders):
        for path in sorted(folder.glob('seed_*/summary.csv')):
            cfg = path.parent / 'config.json'
            if cfg.exists():
                c = json.loads(cfg.read_text())
                for k, v in [('alpha', alpha), ('steps', steps), ('epochs', 500)]:
                    if k in c and v is not None and float(c[k]) != v:
                        raise ValueError(f'{cfg}: expected {k}={v}, got {c[k]}')
            with path.open(newline='') as f:
                for r in csv.DictReader(f):
                    n, s, m = map(int, (r['width'], r['seed'], r['minima_requested']))
                    mode = r['mode']
                    if n not in widths or s not in range(seeds) or mode not in modes or m != (0 if mode == 'mlp' else minima):
                        continue
                    g = groups.setdefault((n, mode), {})
                    if s in g:
                        raise ValueError(f'Duplicate seed {s}: {path}, {n}, {mode}')
                    g[s] = r
    for n in widths:
        for mode in modes:
            if len(groups.get((n, mode), {})) != seeds:
                raise ValueError(f'Expected {seeds} seeds for N={n}, {mode} in {folders}; found {len(groups.get((n, mode), {}))}')
    return groups

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alpha-root', type=Path, default=Path('results/article/spiral_alpha_T32'))
    p.add_argument('--main', type=Path, default=Path('results/article/spiral_experiments_T32_alpha1'))
    p.add_argument('--steps-root', type=Path, default=Path('results/article/spiral_steps'))
    p.add_argument('--extended', type=Path, default=Path('results/article/spiral_steps_extended'))
    p.add_argument('--out', type=Path, default=Path('results/article/spiral_ablation_figures'))
    p.add_argument('--widths', type=int, nargs='+', default=[4,6,8,10])
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--minima', type=int, default=4)
    a = p.parse_args()
    if a.seeds < 2: p.error('At least two seeds are required')
    if len(set(a.widths)) != len(a.widths): p.error('Widths must be unique')
    base = read([a.main], a.widths, a.seeds, a.minima, 1, 32, ('mlp',))
    alpha_data = {}
    for x in ALPHAS[1:]:
        folders = [d for d in a.alpha_root.glob('alpha_*') if d.is_dir() and abs(float(d.name.split('_',1)[1])-x)<1e-8]
        if x == 1 and not folders: folders = [a.main]
        alpha_data[x] = read(folders, a.widths, a.seeds, a.minima, x, 32, MODES)
    step_data = {t: read([r/f'T_{t}' for r in dict.fromkeys((a.steps_root,a.extended))], a.widths,a.seeds,a.minima,1,t,MODES) for t in STEPS}
    step_base = read([r/'T_1' for r in dict.fromkeys((a.steps_root,a.extended))],a.widths,a.seeds,a.minima,1,1,('mlp',))
    def stats(g,n,mode,metric):
        rows = g[n,mode].values()
        if metric == 'accuracy': v = [100*float(r['test_acc']) for r in rows]
        else:
            if any(int(r['inference_batch_size']) != 64 for r in rows): raise ValueError('Expected batch size 64')
            v = [1000 * float(r['median_inference_batch_ms']) / int(r['inference_batch_size']) for r in rows]
        return st.mean(v), st.stdev(v)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':9,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.10,'grid.linewidth':.7})
    palette = {4:'#4682B4', 6:'#8FB9D4', 8:'#E68632', 10:'#FDBE85'}
    if any(n not in palette for n in a.widths): p.error('Supported widths: 4, 6, 8, 10')
    colors = {n: palette[n] for n in a.widths}
    styles = {'fixed':('-', 'o'), 'hebbian':('--','s'), 'mlp':(':',None)}
    def handles():
        return [Line2D([0],[0],color=colors[n],lw=2,label=f'N={n}') for n in a.widths]+[Line2D([0],[0],color='#777777',linestyle=styles[m][0],marker=styles[m][1],label=l, lw=1.5, markersize=4) for m,l in [('fixed','Fixed EN (solid)'),('hebbian','Hebbian EN (dashed)'),('mlp','MLP (dotted)')]]
    def draw(ax,kind):
        coupling = kind=='alpha'; metric = 'latency' if kind=='latency' else 'accuracy'
        xs = ALPHAS if coupling else STEPS
        baseline = base if coupling else step_base
        if metric == 'latency':
            means = [stats(baseline,n,'mlp',metric)[0] for n in a.widths]
            ax.axhspan(min(means),max(means),color='#777777',alpha=.15,linewidth=0)
            ax.axhline(st.mean(means),color='#777777',ls=':',lw=1.2)
        for n in a.widths:
            b,bs = stats(baseline,n,'mlp',metric)
            if metric == 'accuracy':
                ax.axhline(b,color=colors[n],ls=':',lw=1.1,alpha=.85)
            for mode in MODES:
                pairs = [(b,bs) if coupling and x==0 else stats((alpha_data if coupling else step_data)[x],n,mode,metric) for x in xs]
                y,sd = np.array(pairs).T
                ls,mk=styles[mode]
                ax.plot(xs,y,color=colors[n],ls=ls,marker=mk,ms=3,lw=1.4,alpha=1)
                lo,hi=y-sd,y+sd
                if metric=='accuracy': lo,hi=np.clip(lo,0,100),np.clip(hi,0,100)
                else: lo=np.where(lo>0,lo,np.nan)
                ax.fill_between(xs,lo,hi,color=colors[n],alpha=.035,linewidth=0)
        ax.set_xlabel(r'Energy coupling $\alpha$' if coupling else r'Relaxation steps $T$')
        ax.set_ylabel('Test accuracy (%)' if metric=='accuracy' else r'Inference time ($\mu$s/sample)')
        if not coupling: ax.set_xscale('log',base=2)
        ax.set_xticks(xs,labels=[f'{x:g}' for x in xs])
        if metric=='latency': ax.set_yscale('log')
        else: ax.set_ylim(60,102)
        ax.minorticks_off()
        ax.grid(True); ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    a.out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        for ext in ('pdf','png'):
            path=a.out/f'{name}.{ext}'
            fig.savefig(path,dpi=300,bbox_inches='tight'); print('Saved:',path)
        panels = {'spirals_steps': 'a', 'spirals_latency': 'b'}

        if name in panels:
            letter = panels[name]

            fig.axes[0].set_title(
                f"({letter})",
                loc="left",
                fontsize=13,
                fontweight="bold",
                pad=8,
            )

            fig.tight_layout(rect=(0, 0.15, 1, 1))

            for ext in ("pdf", "png"):
                path = a.out / f"{name}_{letter}.{ext}"
                fig.savefig(path, dpi=300)
                print(f"Saved: {path}")

        plt.close(fig)
    kinds=('alpha','steps','latency')
    for kind in kinds:
        fig,ax=plt.subplots(figsize=(5.4,3.8)); draw(ax,kind)
        fig.legend(handles=handles(),loc='lower center',ncol=4,frameon=False)
        fig.tight_layout(rect=(0,.15,1,1)); save(fig,f'spirals_{kind}')
    fig,axes=plt.subplots(1,3,figsize=(12,3.9))
    for ax,kind,title in zip(axes,kinds,['(a) Energy coupling','(b) Relaxation depth','(c) Computational cost']):
        draw(ax, kind)
        ax.set_title(
            f"({chr(97 + len(ax.figure.axes[:ax.figure.axes.index(ax)]))})",
            loc="left",
            fontsize=12,
            fontweight="bold",
            pad=5,
        )
    fig.legend(handles=handles(),loc='lower center',ncol=len(handles()),frameon=False,columnspacing=1.0,handletextpad=.5)
    fig.tight_layout(rect=(0,.075,1,1)); save(fig,'spirals_ablations_merged')

if __name__=='__main__': main()
