#!/usr/bin/env python3
"""Stationary, task-free single-neuron attractor capacity experiment.

Uses the same 2D energy, RBF basis, input-driven rho mixture, fast relaxation,
minima detection and autonomous retrieval as one_neuron_rho_ablation.py.

For each N, all N input groups are sampled uniformly throughout training.
All N share a fixed input domain and 19x19 basis. Plots reproduce the
original 5x3 energy-landscape evolution for the selected visualization seed.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.ndimage import minimum_filter


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='results/one_neuron_capacity')
    p.add_argument('--patterns', default='5,10,15,20,30,40,50')
    p.add_argument('--rhos', default='0,0.25,0.5,0.75,1')
    p.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--basis-side', type=int, default=19)
    p.add_argument('--sigma', type=float, default=.20)
    p.add_argument('--eta', type=float, default=.035)
    p.add_argument('--decay', type=float, default=0.)
    p.add_argument('--kappa', type=float, default=.12)
    p.add_argument('--input-noise', type=float, default=.06)
    p.add_argument('--input-pull', type=float, default=1.2)
    p.add_argument('--grid-size', type=int, default=160)
    p.add_argument('--retrieval-trials', type=int, default=10)
    p.add_argument('--retrieval-noise', type=float, default=.06)
    p.add_argument('--plot-seed', type=int, default=0, help='Generate 5x3 landscape grids for this seed; -1 disables')
    p.add_argument('--domain', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=0., help='Default 0: uniform sampling, same distribution for every N')
    p.add_argument('--nested-patterns', action='store_true', help='Use the first N points of a shared max-N sequence for each seed')
    return p.parse_args()


def numbers(s, kind):
    return [kind(x.strip()) for x in s.split(',') if x.strip()]


def make_groups(rng, n, domain, minimum):
    points=[]
    for _ in range(n):
        for _ in range(100000):
            c=rng.uniform(-domain,domain,2)
            if all(np.linalg.norm(c-q)>minimum for q in points):
                points.append(c)
                break
        else:
            raise ValueError(f'Cannot place {n} patterns with minimum separation {minimum:g}; reduce it')
    return np.asarray(points)


class Neuron:
    def __init__(self, centers, args):
        self.c=centers
        self.a=args
        self.w=np.zeros(len(centers))

    def phi(self,z):
        q=(np.asarray(z)[...,None,:]-self.c)/self.a.sigma
        return np.exp(-.5*np.sum(q*q,axis=-1))

    def energy(self,z):
        z=np.asarray(z)
        return .5*self.a.kappa*np.sum(z*z,axis=-1)-self.phi(z)@self.w

    def grad(self,z):
        q=z[None,:]-self.c
        f=self.phi(z)
        return self.a.kappa*z+np.sum((self.w*f)[:,None]*q,axis=0)/self.a.sigma**2

    def relax(self,u):
        a=self.a
        result=minimize(lambda z:self.energy(z)+.5*a.input_pull*np.sum((z-u)**2),
                        x0=np.asarray(u).copy(),
                        jac=lambda z:self.grad(z)+a.input_pull*(z-u),
                        method='L-BFGS-B',bounds=[(-2.3,2.3)]*2,
                        options={'maxiter':60,'ftol':1e-9})
        return result.x

    def learn(self,u,rho):
        z=self.relax(u)
        pre=self.phi(u)
        post=self.phi(z)
        h=pre*((1-rho)*post+rho*pre)
        self.w=(1-self.a.decay)*self.w+self.a.eta*h


def minima_on_grid(model,grid,xs):
    low=minimum_filter(grid,size=5,mode='nearest')
    mask=(grid<=low+1e-12)
    mask[:2,:]=False;mask[-2:,:]=False
    mask[:,:2]=False;mask[:,-2:]=False
    yy,xx=np.where(mask)
    solutions=[]
    for i,j in zip(yy,xx):
        r=minimize(model.energy,np.array([xs[j],xs[i]]),jac=model.grad,
                   method='L-BFGS-B',bounds=[(-2.3,2.3)]*2)
        if not r.success:continue
        z=r.x
        if any(np.linalg.norm(z-q)<.07 for q in solutions):continue
        h=1e-3
        H=np.column_stack([(model.grad(z+np.eye(2)[k]*h)-model.grad(z-np.eye(2)[k]*h))/(2*h)
                           for k in range(2)])
        if np.linalg.eigvalsh((H+H.T)/2).min()>1e-4:solutions.append(z)
    return np.asarray(solutions).reshape(-1,2)


def evaluate(model,groups,a,rng,with_landscape=False):
    xs=np.linspace(-2.3,2.3,a.grid_size)
    X,Y=np.meshgrid(xs,xs)
    E=model.energy(np.stack([X,Y],axis=-1))
    minima=minima_on_grid(model,E,xs)
    labels=[]
    for g in groups:
        z=model.relax(g)
        r=minimize(model.energy,z,jac=model.grad,method='L-BFGS-B',bounds=[(-2.3,2.3)]*2)
        labels.append(int(np.argmin(np.linalg.norm(minima-r.x,axis=1))) if len(minima) else -1)
    counts={k:labels.count(k) for k in set(labels)}
    exclusive=np.array([k>=0 and counts[k]==1 for k in labels],dtype=bool)
    success=0
    for i,g in enumerate(groups):
        for _ in range(a.retrieval_trials):
            u=g+rng.normal(0,a.retrieval_noise,2)
            z=model.relax(u)
            r=minimize(model.energy,z,jac=model.grad,method='L-BFGS-B',bounds=[(-2.3,2.3)]*2)
            pred=int(np.argmin(np.linalg.norm(minima-r.x,axis=1))) if len(minima) else -1
            success+=int(exclusive[i] and pred==labels[i])
    n=len(groups)
    record={'minima':len(minima),'assigned_minima':len(set(labels)-{-1}),
            'exclusive':int(exclusive.sum()),'exclusive_fraction':float(exclusive.mean()),
            'retrieval':success/(n*a.retrieval_trials),
            'conditional_recovery':success/(int(exclusive.sum())*a.retrieval_trials) if exclusive.any() else 0.,
            'min_pairwise_distance':float(min(np.linalg.norm(groups[i]-groups[j])
                                              for i in range(n) for j in range(i+1,n))) if n>1 else float('nan')}
    return record,(E,minima) if with_landscape else None


def plot_evolution(out,N,rho,groups,snapshots,a):
    xs=np.linspace(-2.3,2.3,a.grid_size)
    X,Y=np.meshgrid(xs,xs)
    lo=min(s[1].min() for s in snapshots);hi=max(s[1].max() for s in snapshots)
    fig,axes=plt.subplots(5,3,figsize=(13,19),constrained_layout=True)
    for ax,(step,E,mins,metrics) in zip(axes.flat,snapshots):
        ax.contourf(X,Y,E,levels=np.linspace(lo,hi,40),cmap='viridis',extend='both')
        ax.scatter(groups[:,0],groups[:,1],marker='x',s=24,c='red',linewidths=1)
        if len(mins):ax.scatter(mins[:,0],mins[:,1],s=16,c='cyan',edgecolors='black',linewidths=.3)
        ax.set(xlim=(-2.3,2.3),ylim=(-2.3,2.3),
               title=f'N={N} | minima={len(mins)} | exclusive={metrics["exclusive"]}/{N}\nstep {step}')
        ax.set_aspect('equal')
    fig.suptitle(f'Stationary capacity | rho={rho:g} | N={N} | decay={a.decay:g}')
    fig.savefig(out/f'evolution_rho_{rho:g}_N{N}.png',dpi=140)
    plt.close(fig)


def plot_capacity(out,records):
    final=[r for r in records if r['final']]
    if not final:return
    rhos=sorted(set(r['rho'] for r in final))
    Ns=sorted(set(r['N'] for r in final))
    fig,axs=plt.subplots(1,3,figsize=(16,4.5),constrained_layout=True)
    for rho in rhos:
        ss=[r for r in final if r['rho']==rho]
        for ax,key in zip(axs,['minima','exclusive','retrieval']):
            means=[];std=[]
            for n in Ns:
                vals=np.array([r[key] for r in ss if r['N']==n])
                means.append(vals.mean() if len(vals) else np.nan)
                std.append(vals.std(ddof=1) if len(vals)>1 else 0)
            ax.errorbar(Ns,means,yerr=std,marker='o',capsize=2,label=f'rho={rho:g}')
    for ax,title in zip(axs,['Persistent minima','Exclusive memories','Unconditional noisy retrieval']):
        ax.set(xlabel='Number of input patterns',title=title)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    axs[2].set_ylim(0,1.05)
    fig.savefig(out/'capacity_comparison.png',dpi=170)
    plt.close(fig)


def main():
    a=parse_args()
    Ns=numbers(a.patterns,int);rhos=numbers(a.rhos,float);seeds=numbers(a.seeds,int)
    if not Ns or min(Ns)<2 or len(set(Ns))!=len(Ns):raise ValueError('patterns must be unique integers >=2')
    if not rhos or any(not 0<=x<=1 for x in rhos) or len(set(rhos))!=len(rhos):raise ValueError('rhos must be unique in [0,1]')
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('seeds must be unique')
    if a.steps_per_pattern<1 or a.retrieval_trials<1:raise ValueError('steps-per-pattern and retrieval-trials must be positive')
    if a.grid_size<10:raise ValueError('grid-size must be >=10')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    axis=np.linspace(-2.1,2.1,a.basis_side)
    Xc,Yc=np.meshgrid(axis,axis)
    centers=np.stack([Xc.ravel(),Yc.ravel()],axis=1)
    records=[]
    fieldnames=['seed','N','rho','step','total_steps','final','minima','assigned_minima','exclusive',
                'exclusive_fraction','retrieval','conditional_recovery','min_pairwise_distance']
    with (out/'all_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader()
        for seed in seeds:
            shared=make_groups(np.random.default_rng(seed),max(Ns),a.domain,a.min_separation) if a.nested_patterns else None
            for N in Ns:
                groups=shared[:N] if shared is not None else make_groups(np.random.default_rng(seed+1000003*N),N,a.domain,a.min_separation)
                total=N*a.steps_per_pattern
                # Original 5x3 evolution plot: 15 equally spaced snapshots, no tasks.
                checkpoints=sorted(set(max(1,round(total*k/15)) for k in range(1,16))) if seed==a.plot_seed else [total]
                models={rho:Neuron(centers,a) for rho in rhos}
                snapshots={rho:[] for rho in rhos}
                train_rng=np.random.default_rng(seed+7919*N)
                for step in range(1,total+1):
                    u=groups[train_rng.integers(N)]+train_rng.normal(0,a.input_noise,2)
                    for rho,m in models.items():m.learn(u,rho)
                    if step not in checkpoints:continue
                    for rho,m in models.items():
                        eval_rng=np.random.default_rng(np.random.SeedSequence([seed,N,int(round(rho*10000)),step,2027]))
                        metrics,landscape=evaluate(m,groups,a,eval_rng,with_landscape=seed==a.plot_seed)
                        record=dict(seed=seed,N=N,rho=rho,step=step,total_steps=total,
                                    final=step==total,**metrics)
                        writer.writerow(record);f.flush();records.append(record)
                        if landscape is not None:snapshots[rho].append((step,*landscape,metrics))
                        if step==total:
                            print(f'seed={seed} N={N} rho={rho:g} minima={metrics["minima"]} '
                                  f'exclusive={metrics["exclusive"]}/{N} retrieval={metrics["retrieval"]:.3f}',flush=True)
                if seed==a.plot_seed:
                    for rho in rhos:plot_evolution(out,N,rho,groups,snapshots[rho],a)
                    fig,axs=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
                    for rho in rhos:
                        rr=[r for r in records if r['seed']==seed and r['N']==N and r['rho']==rho]
                        for ax,key in zip(axs,['minima','exclusive_fraction','retrieval']):
                            ax.plot([r['step'] for r in rr],[r[key] for r in rr],marker='o',label=f'rho={rho:g}')
                    for ax,title in zip(axs,['Detected persistent minima','Fraction with unique attractor',
                                             'Unconditional noisy retrieval']):
                        ax.set(title=title,xlabel='Training presentations');ax.grid(alpha=.2);ax.legend(fontsize=8)
                    fig.savefig(out/f'comparison_rho_N{N}.png',dpi=170);plt.close(fig)
    plot_capacity(out,records)
    # Mean and sample standard deviation across seeds at the final checkpoint.
    with (out/'summary.csv').open('w',newline='') as f:
        keys=['N','rho','n_seeds']+[f'{k}_{stat}' for k in ['minima','exclusive','exclusive_fraction','retrieval','conditional_recovery'] for stat in ['mean','sd']]
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for N in Ns:
            for rho in rhos:
                rr=[r for r in records if r['N']==N and r['rho']==rho and r['final']]
                row=dict(N=N,rho=rho,n_seeds=len(rr))
                for k in ['minima','exclusive','exclusive_fraction','retrieval','conditional_recovery']:
                    vals=np.asarray([r[k] for r in rr],dtype=float)
                    row[k+'_mean']=float(vals.mean());row[k+'_sd']=float(vals.std(ddof=1)) if len(vals)>1 else float('nan')
                w.writerow(row)
    print('Saved to',out.resolve(),flush=True)

if __name__=='__main__':main()
