#!/usr/bin/env python3
"""25-panel (5x5) 1D adaptive Gaussian neuron experiment using supplied core.
Rows: maximum allocated Gaussian bases N; columns: input groups G.
Each panel shows five training snapshots, target inputs, and final minima.
"""
import argparse, csv, importlib.util, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def load_core(path):
    spec=importlib.util.spec_from_file_location('adaptive_gaussian_core',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def energy_curve(model, grid, chunk=512):
    e=0.5*model.kappa*grid**2
    if len(model.c):
        c=model.c[:,0]
        for start in range(0,len(grid),chunk):
            z=grid[start:start+chunk,None]
            e[start:start+chunk]-=np.exp(-0.5*((z-c[None,:])/model.sigma)**2)@model.w
    return e


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='src/article_experiments/core/one_neuron_adaptive_gaussian.py')
    p.add_argument('--out',default='results/article/one_neuron_1d_25')
    p.add_argument('--values',default='2,4,8,16,32',help='Five values for N and G')
    p.add_argument('--steps-per-group',type=int,default=150)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--rho',type=float,default=1.0)
    p.add_argument('--sigma',type=float,default=0.22)
    p.add_argument('--kappa',type=float,default=0.12)
    p.add_argument('--input-pull',type=float,default=1.2)
    p.add_argument('--eta',type=float,default=0.035)
    p.add_argument('--decay',type=float,default=0.)
    p.add_argument('--novelty-threshold',type=float,default=1.5)
    p.add_argument('--initial-weight',type=float,default=0.05)
    p.add_argument('--input-noise',type=float,default=0.06)
    p.add_argument('--grid-size',type=int,default=1601)
    a=p.parse_args()
    vals=[int(v) for v in a.values.split(',')]
    if len(vals)!=5 or any(v<1 for v in vals): p.error('--values requires five positive integers')
    if not 0<=a.rho<=1 or a.sigma<=0: p.error('rho must be in [0,1], sigma > 0')
    core=load_core(a.source)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    grid=np.linspace(-2.3,2.3,a.grid_size)
    fig,axes=plt.subplots(5,5,figsize=(19,14),sharex=True,constrained_layout=True)
    colors=plt.get_cmap('viridis')(np.linspace(.15,.9,5))
    rows=[]
    for i,n in enumerate(vals):
        for j,g in enumerate(vals):
            rng=np.random.default_rng(np.random.SeedSequence([a.seed,n,g]))
            groups=np.linspace(-1.7,1.7,g) if g>1 else np.array([0.])
            # The supplied Neuron dynamically allocates centers. N is a strict cap,
            # not a preinitialized bank of N Gaussian functions.
            model=core.Neuron(np.empty((0,1)),a.sigma,a.kappa,a.input_pull,
                              a.eta,a.decay,a.novelty_threshold,n,a.initial_weight)
            total=a.steps_per_group*g
            checkpoints=sorted(set([0]+[round(total*k/4) for k in range(1,5)]))
            snapshots={0:energy_curve(model,grid)}
            for t in range(1,total+1):
                u=np.array([float(rng.choice(groups)+rng.normal(0,a.input_noise))])
                model.update(u,a.rho)
                if t in checkpoints: snapshots[t]=energy_curve(model,grid)
            ax=axes[i,j]
            for k,t in enumerate(checkpoints):
                ax.plot(grid,snapshots[t],color=colors[k],lw=1.3 if k<4 else 2.2,
                        label=f'{round(t/total*100)}%')
            final=snapshots[total]
            idx,_=find_peaks(-final,prominence=max(0.01,0.015*np.ptp(final)),distance=max(1,round(.04/(grid[1]-grid[0]))))
            ax.scatter(grid[idx],final[idx],s=16,color='#E47B4A',zorder=4)
            for x in groups: ax.axvline(x,color='gray',lw=.55,ls=':',alpha=.3)
            ax.set_title(f'N={n}, G={g} | minima={len(idx)}, bases={len(model.c)}',fontsize=9)
            ax.grid(alpha=.12)
            if i==4: ax.set_xlabel('State z')
            if j==0: ax.set_ylabel('Energy E(z)')
            rows.append(dict(N=n,G=g,seed=a.seed,rho=a.rho,sigma=a.sigma,
                             steps=total,allocated_bases=len(model.c),
                             detected_minima=len(idx),target_groups=g))
            print(f'N={n} G={g} minima={len(idx)} bases={len(model.c)}',flush=True)
    handles=[plt.Line2D([0],[0],color=colors[k],lw=2,label=f'{25*k}% training') for k in range(5)]
    handles += [plt.Line2D([0],[0],marker='o',ls='',color='#E47B4A',label='Detected minima')]
    fig.legend(handles=handles,loc='outside lower center',ncol=6,fontsize=9)
    fig.suptitle(f'1D adaptive Gaussian energy neuron | rho={a.rho:g}, sigma={a.sigma:g}',fontsize=16)
    fig.savefig(out/'energy_1d_25_panels.png',dpi=180)
    fig.savefig(out/'energy_1d_25_panels.pdf')
    plt.close(fig)
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Saved to',out.resolve(),flush=True)

if __name__=='__main__':main()
