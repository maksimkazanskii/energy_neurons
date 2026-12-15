#!/usr/bin/env python3
"""Aggregate E2 and reuse alpha=0.5 and MLP from E1; plot mean +/- sample SD."""
import argparse,csv,statistics as st
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/spirals_alpha'))
    p.add_argument('--e1',type=Path,default=Path('results/spirals_multidimensional_5seeds'))
    a=p.parse_args(); groups={}; widths=[4,6,8,10]
    def read(root,alpha,e1=False):
        for f in sorted(root.glob('seed_*/summary.csv')):
            with f.open() as stream:
                for r in csv.DictReader(stream):
                    try:
                        n=int(r['width']); m=int(r['minima_requested']); seed=int(r['seed']); mode=r['mode']; tr=float(r['train_acc'])*100; te=float(r['test_acc'])*100
                    except (KeyError,TypeError,ValueError): continue
                    if n not in widths or seed not in range(5): continue
                    if mode=='mlp' and e1: key=(n,'mlp',None)
                    elif mode in ('fixed','hebbian') and m==8: key=(n,mode,alpha)
                    else: continue
                    if seed in groups.setdefault(key,{}): raise ValueError(f'Duplicate {key} seed {seed}')
                    groups[key][seed]=(tr,te)
    read(a.e1,.5,True)
    for d in sorted(a.root.glob('alpha_*')): read(d,float(d.name.split('_')[1])) if d.is_dir() else None
    if not groups: raise SystemExit('No results found')
    a.root.mkdir(parents=True,exist_ok=True)
    def stats(v): return (st.mean(v),st.stdev(v) if len(v)>1 else None) if v else (None,None)
    def fmt(v): return '—' if v[0] is None else f'{v[0]:.2f}'+(f' ± {v[1]:.2f}' if v[1] is not None else '')
    rows=[]
    for (n,mode,alpha),rs in sorted(groups.items(),key=lambda x:(x[0][0],-1 if x[0][2] is None else x[0][2],x[0][1])):
        base=groups.get((n,'mlp',None),{}); fixed=groups.get((n,'fixed',alpha),{})
        tr=stats([r[0] for r in rs.values()]); te=stats([r[1] for r in rs.values()]); dm=stats([r[1]-base[s][1] for s,r in rs.items() if s in base]); df=stats([r[1]-fixed[s][1] for s,r in rs.items() if s in fixed]) if mode=='hebbian' else (None,None)
        rows.append([n,mode,alpha,len(rs),*tr,*te,*dm,*df]); print(f'| {n} | {mode} | {alpha if alpha is not None else "—"} | {len(rs)} | {fmt(tr)} | {fmt(te)} | {fmt(dm)} | {fmt(df)} |')
    with (a.root/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['width','mode','alpha','seeds','train_mean','train_sd','test_mean','test_sd','delta_mlp_mean','delta_mlp_sd','delta_fixed_mean','delta_fixed_sd']); w.writerows(rows)
    try:
        import matplotlib.pyplot as plt
    except ImportError: print('Install matplotlib to generate figure'); return
    fig,axes=plt.subplots(2,2,figsize=(8,6),sharex=True,sharey=True)
    for n,ax in zip(widths,axes.flat):
        base=groups.get((n,'mlp',None),{})
        if len(base)==5:
            mu,sd=stats([v[1] for v in base.values()]); ax.axhline(mu,color='gray',ls='--',label='MLP'); ax.axhspan(mu-sd,mu+sd,color='gray',alpha=.1)
        for mode,color in [('fixed','steelblue'),('hebbian','darkorange')]:
            points=[]
            for alpha in [0,.1,.25,.5,.75,1.]:
                rs=groups.get((n,mode,alpha),{})
                if len(rs)==5: points.append((alpha,*stats([v[1] for v in rs.values()])))
            if points:
                x,y,e=zip(*points); ax.errorbar(x,y,yerr=e,marker='o',color=color,label=mode,capsize=3)
        ax.set_title(f'Width {n}'); ax.set_xlabel(r'$\alpha$'); ax.set_ylabel('Test accuracy (%)'); ax.set_xticks([0,.1,.25,.5,.75,1]); ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.root/'alpha_accuracy.pdf'); plt.close(fig)
if __name__=='__main__': main()
