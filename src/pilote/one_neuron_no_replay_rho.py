#!/usr/bin/env python3
"""Replay-free sequential attractor retention: rho x weight-decay ablation.

Standalone implementation of a 2D Gaussian-basis energy neuron.
Training groups are introduced in stages and NEVER revisited during training.
Post-task attractors are tracked by clean-cue basin assignment and location.
Position retention uses a user-configurable tolerance and is only a proxy for
longitudinal attractor identity. Evaluation does not update weights.

Dependencies: numpy scipy pandas matplotlib
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def centers_for_seed(seed, n, low=-1.7, high=1.7, min_sep=.68):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        centers = []
        for _ in range(150000):
            x = rng.uniform(low, high, size=2)
            if all(np.linalg.norm(x-y) >= min_sep for y in centers):
                centers.append(x)
                if len(centers) == n:
                    return np.asarray(centers)
    raise RuntimeError('Cannot pack requested centers: decrease --min-separation or expand domain')


class Neuron:
    def __init__(self, sigma, kappa, gamma, lr, decay):
        self.c = np.array(list(itertools.product(np.linspace(-2.1,2.1,19), repeat=2)))
        self.w = np.zeros(len(self.c), dtype=np.float64)
        self.sigma = sigma
        self.kappa = kappa
        self.gamma = gamma
        self.lr = lr
        self.decay = decay

    def basis(self, z):
        delta = self.c - z
        return np.exp(-np.einsum('ij,ij->i',delta,delta)/(2*self.sigma**2))

    def energy_grad(self, z, u=None):
        d = z - self.c
        phi = np.exp(-np.einsum('ij,ij->i',d,d)/(2*self.sigma**2))
        e = .5*self.kappa*np.dot(z,z) - np.dot(self.w,phi)
        grad = self.kappa*z + np.sum((self.w*phi)[:,None]*d,axis=0)/self.sigma**2
        if u is not None:
            e += .5*self.gamma*np.dot(z-u,z-u)
            grad += self.gamma*(z-u)
        return float(e),grad

    def relax(self, start, u=None):
        result = minimize(lambda z: self.energy_grad(z,u), np.asarray(start,dtype=float),
                          jac=True, method='L-BFGS-B', bounds=[(-2.3,2.3)]*2,
                          options={'maxiter':75,'ftol':1e-9})
        return result.x

    def update(self, u, rho):
        # Relaxation under temporary input pull; then update persistent weights.
        z = self.relax(u,u)
        pu = self.basis(u)
        pz = self.basis(z)
        self.w *= (1-self.decay)
        self.w += self.lr*pu*((1-rho)*pz+rho*pu)

    def autonomous(self, cue):
        # Input-driven initialization, followed by relaxation with input removed.
        z = self.relax(cue,cue)
        return self.relax(z,None)


def evaluate(model, group_centers, learned, rng, noises, trials, task, seed, rho, decay, tol, groups_per_task):
    # First find each center's attractor; group identity is based on its basin.
    end = np.array([model.autonomous(c) for c in group_centers[:learned]])
    # Merge destinations into stable minima using distance tolerance.
    clusters = []
    labels = []
    for p in end:
        match = next((i for i,q in enumerate(clusters) if np.linalg.norm(p-q)<tol),None)
        if match is None:
            match = len(clusters)
            clusters.append(p)
        labels.append(match)
    labels = np.array(labels)
    exclusive = np.array([np.sum(labels==j)==1 for j in labels])
    rows=[]
    for noise in noises:
        hits=np.zeros(learned,dtype=int)
        for i,c in enumerate(group_centers[:learned]):
            for _ in range(trials):
                dest=model.autonomous(c+rng.normal(0,noise,2))
                # Success requires exclusive attractor and matching clean basin.
                hits[i] += bool(exclusive[i] and np.linalg.norm(dest-end[i])<tol)
        for i in range(learned):
            rows.append(dict(seed=seed,rho=rho,decay=decay,task=task,group=i,
                             group_age=task-(i//groups_per_task+1),noise=noise,
                             exclusive=int(exclusive[i]),retrieval=hits[i]/trials,
                             minimum_x=end[i,0],minimum_y=end[i,1],
                             learned_in_task=i//groups_per_task+1))
    return rows


def run(seed,rho,decay,args,out):
    centers=centers_for_seed(seed,args.groups,args.domain_low,args.domain_high,args.min_separation)
    model=Neuron(args.sigma,args.kappa,args.gamma,args.lr,decay)
    rng=np.random.default_rng(seed+1000003)
    rows=[]
    previous={}
    for task in range(1,args.tasks+1):
        start=(task-1)*args.groups_per_task
        stop=task*args.groups_per_task
        for step in range(args.steps_per_task):
            u=centers[rng.integers(start,stop)]
            if args.train_noise:
                u=u+rng.normal(0,args.train_noise,2)
            model.update(u,rho)
        current=evaluate(model,centers,stop,rng,args.noises,args.trials,
                         task,seed,rho,decay,args.match_tolerance,args.groups_per_task)
        for row in current:
            i=row['group']
            old=previous.get(i)
            row['was_exclusive_previous_task']=int(old['exclusive']) if old is not None else np.nan
            row['attractor_displacement']=float(np.linalg.norm(
                np.array([row['minimum_x'],row['minimum_y']])-
                np.array([old['minimum_x'],old['minimum_y']]))) if old is not None else np.nan
            row['retained_from_previous']=int(bool(old['exclusive']) and bool(row['exclusive'])
                and row['attractor_displacement']<args.retention_tolerance) if old is not None else np.nan
        previous={r['group']:r for r in current if r['noise']==0}
        rows.extend(current)
        sub=pd.DataFrame(rows)
        last=sub[(sub.task==task)&(sub.noise==0)]
        print(f'seed={seed} rho={rho:g} decay={decay:g} task={task} '
              f'exclusive={last.exclusive.sum()}/{len(last)} '
              f'retrieval={last.retrieval.mean():.3f}',flush=True)
    pd.DataFrame(rows).to_csv(out/f'seed{seed}_rho{rho:g}_decay{decay:g}.csv',index=False)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--rhos',default='0,0.25,0.5,0.75,1')
    p.add_argument('--decays',default='0,0.00002,0.0002')
    p.add_argument('--out',type=Path,default=Path('results/no_replay_rho'))
    p.add_argument('--tasks',type=int,default=5)
    p.add_argument('--groups-per-task',type=int,default=3)
    p.add_argument('--steps-per-task',type=int,default=4800)
    p.add_argument('--sigma',type=float,default=.20)
    p.add_argument('--kappa',type=float,default=.12)
    p.add_argument('--gamma',type=float,default=1.2)
    p.add_argument('--lr',type=float,default=.035)
    p.add_argument('--train-noise',type=float,default=.06)
    p.add_argument('--noises',default='0,0.05,0.1,0.2')
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--match-tolerance',type=float,default=.08)
    p.add_argument('--retention-tolerance',type=float,default=.25,
                   help='Max drift of a previously exclusive attractor to count as position-retained')
    p.add_argument('--domain-low',type=float,default=-1.7)
    p.add_argument('--domain-high',type=float,default=1.7)
    p.add_argument('--min-separation',type=float,default=.68)
    args=p.parse_args()
    args.groups=args.tasks*args.groups_per_task
    args.noises=[float(x) for x in args.noises.split(',')]
    args.out.mkdir(parents=True,exist_ok=True)
    config={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()}
    (args.out/'config.json').write_text(json.dumps(config,indent=2))
    all_rows=[]
    for seed in [int(x) for x in args.seeds.split(',')]:
        for rho in [float(x) for x in args.rhos.split(',')]:
            for decay in [float(x) for x in args.decays.split(',')]:
                all_rows.extend(run(seed,rho,decay,args,args.out))
    df=pd.DataFrame(all_rows)
    df.to_csv(args.out/'all_results.csv',index=False)
    summary=df.groupby(['rho','decay','task','noise'],as_index=False).agg(
        exclusive_fraction=('exclusive','mean'),retrieval_accuracy=('retrieval','mean'),
        previous_exclusive=('was_exclusive_previous_task','sum'),
        position_retained=('retained_from_previous','sum'),
        mean_attractor_displacement=('attractor_displacement','mean'))
    summary.to_csv(args.out/'summary.csv',index=False)
    print('\nFinal-task, zero-noise summary:')
    print(summary[(summary.task==args.tasks)&(summary.noise==0)].to_string(index=False))
    print('Saved:',args.out.resolve())

if __name__=='__main__':
    main()
