#!/usr/bin/env python3
"""2D continual attractor learning, rho-mixture ablation.
Five sequential stages, three snapshots each. No manually seeded minima.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.ndimage import minimum_filter

def args_parse():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="results/consolidation_2d")
    p.add_argument("--steps-per-stage",type=int,default=4800)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--basis-side",type=int,default=19)
    p.add_argument("--sigma",type=float,default=.20)
    p.add_argument("--eta",type=float,default=.035)
    p.add_argument("--decay",type=float,default=.0002)
    p.add_argument("--kappa",type=float,default=.12)
    p.add_argument("--input-noise",type=float,default=.06)
    p.add_argument("--input-pull",type=float,default=1.2)
    p.add_argument("--consolidation-rate",type=float,default=.005)
    p.add_argument("--alpha",type=float,default=2.0)
    p.add_argument("--beta",type=float,default=2.0)
    p.add_argument("--rho-grid",default="0,0.25,0.5,0.75,1.0",
                   help="Comma-separated input-driven learning fractions")
    p.add_argument("--consolidation-mode",choices=["none","plasticity","both"],
                   default="none")
    p.add_argument("--grid-size",type=int,default=160)
    p.add_argument("--retrieval-trials",type=int,default=10)
    return p.parse_args()

def make_groups(rng,n=15,minimum=.68):
    points=[]
    for _ in range(n):
        for _ in range(100000):
            c=rng.uniform(-1.7,1.7,2)
            if all(np.linalg.norm(c-q)>minimum for q in points):
                points.append(c);break
        else: raise RuntimeError("Cannot place separated input groups")
    return np.array(points)

class Neuron:
    def __init__(self,centers,a):
        self.c=centers;self.a=a
        self.w=np.zeros(len(centers));self.s=np.zeros(len(centers))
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
        # Fast dynamics: input temporarily pulls state toward u.
        # Learning changes only the persistent E0, not this input term.
        a=self.a
        result=minimize(
            lambda z: self.energy(z)+.5*a.input_pull*np.sum((z-u)**2),
            x0=np.asarray(u).copy(),
            jac=lambda z:self.grad(z)+a.input_pull*(z-u),
            method="L-BFGS-B",
            bounds=[(-2.3,2.3)]*2,
            options={"maxiter":60,"ftol":1e-9}
        )
        return result.x
    def learn(self,u,rho):
        z=self.relax(u)
        pre=self.phi(u)
        post=self.phi(z)
        # rho=0: activation-dependent; rho=1: input-driven.
        # Both terms are local coactivity-like updates.
        h=pre*((1-rho)*post+rho*pre)
        mode=self.a.consolidation_mode
        eta_eff=self.a.eta if mode=="none" else self.a.eta/(1+self.a.alpha*self.s)
        decay_eff=(self.a.decay/(1+self.a.beta*self.s)
                   if mode=="both" else self.a.decay)
        self.w=(1-decay_eff)*self.w+eta_eff*h
        if mode!="none":
            self.s+=self.a.consolidation_rate*post
        return z

def minima_on_grid(model,grid,xs):
    # Candidate detection on sampled E0, then continuous refinement.
    low=minimum_filter(grid,size=5,mode="nearest")
    mask=(grid<=low+1e-12)
    mask[:2,:]=False;mask[-2:,:]=False
    mask[:,:2]=False;mask[:,-2:]=False
    yy,xx=np.where(mask)
    solutions=[]
    for i,j in zip(yy,xx):
        r=minimize(model.energy,np.array([xs[j],xs[i]]),
                   jac=model.grad,method="L-BFGS-B",
                   bounds=[(-2.3,2.3)]*2)
        if not r.success: continue
        z=r.x
        if any(np.linalg.norm(z-q)<.07 for q in solutions):continue
        # Numerical Hessian to reject saddles and flat points.
        h=1e-3
        H=np.column_stack([(model.grad(z+np.eye(2)[k]*h)
                           -model.grad(z-np.eye(2)[k]*h))/(2*h)
                           for k in range(2)])
        if np.linalg.eigvalsh((H+H.T)/2).min()>1e-4:
            solutions.append(z)
    return np.array(solutions).reshape(-1,2)

def diagnostics(model,groups,n_active,a,rng):
    # Identify autonomous persistent minima of E0 (no input).
    xs=np.linspace(-2.3,2.3,a.grid_size)
    X,Y=np.meshgrid(xs,xs)
    pts=np.stack([X,Y],axis=-1)
    E=model.energy(pts)
    minima=minima_on_grid(model,E,xs)
    # Retrieval: relax under input, then remove input and relax in E0.
    # Evaluate group-to-minimum assignments; collisions are failures.
    endpoints=[]
    for g in groups[:n_active]:
        z=model.relax(g)
        r=minimize(model.energy,z,jac=model.grad,method="L-BFGS-B",
                   bounds=[(-2.3,2.3)]*2)
        endpoints.append(r.x)
    endpoints=np.array(endpoints)
    labels=[]
    for z in endpoints:
        labels.append(int(np.argmin(np.linalg.norm(minima-z,axis=1))) if len(minima) else -1)
    unique=len(set(labels)-{-1})
    # Group discrimination: a group counts as correctly assigned only if
    # its stable minimum is not shared with another group.
    counts={k:labels.count(k) for k in set(labels)}
    distinct=sum(k>=0 and counts[k]==1 for k in labels)/n_active
    # Robustness: noisy group samples should reach the same persistent minimum.
    success=0;total=0
    for i,g in enumerate(groups[:n_active]):
        if labels[i]<0 or counts[labels[i]]!=1:continue
        for _ in range(a.retrieval_trials):
            u=g+rng.normal(0,a.input_noise,2)
            z=model.relax(u)
            r=minimize(model.energy,z,jac=model.grad,method="L-BFGS-B",
                       bounds=[(-2.3,2.3)]*2)
            pred=int(np.argmin(np.linalg.norm(minima-r.x,axis=1))) if len(minima) else -1
            success+=(pred==labels[i]);total+=1
    robust=success/total if total else 0.
    return X,Y,E,minima,unique,distinct,robust,labels

def main():
    a=args_parse()
    if a.steps_per_stage<3:raise ValueError("Need >=3 steps per stage")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed)
    groups=make_groups(rng)
    axis=np.linspace(-2.1,2.1,a.basis_side)
    Xc,Yc=np.meshgrid(axis,axis)
    centers=np.stack([Xc.ravel(),Yc.ravel()],axis=1)
    rhos=[float(x.strip()) for x in a.rho_grid.split(",")]
    if not rhos or any(not 0<=r<=1 for r in rhos) or len(set(rhos))!=len(rhos):
        raise ValueError("rho-grid must contain unique values in [0,1]")
    models={rho:Neuron(centers,a) for rho in rhos}
    # Same presentation sequence and input noise across all variants.
    records=[]
    snapshots={rho:[] for rho in rhos}
    boundaries=sorted(set([a.steps_per_stage//3,2*a.steps_per_stage//3,a.steps_per_stage]))
    if len(boundaries)!=3:raise ValueError("Cannot make 3 distinct snapshots")
    for stage in range(1,6):
        active=stage*3
        for t in range(1,a.steps_per_stage+1):
            i=rng.integers(active)
            u=groups[i]+rng.normal(0,a.input_noise,2)
            for rho,model in models.items():model.learn(u,rho)
            if t not in boundaries:continue
            step=(stage-1)*a.steps_per_stage+t
            for rho,model in models.items():
                # Independent RNG for diagnostics, so evaluations do not
                # alter the training input stream.
                test_rng=np.random.default_rng(a.seed+step+int(rho*10000))
                X,Y,E,mins,unique,distinct,robust,labels=diagnostics(
                    model,groups,active,a,test_rng)
                records.append(dict(rho=rho,stage=stage,step=step,
                    groups=active,minima=len(mins),assigned_minima=unique,
                    distinct_group_fraction=distinct,noisy_recovery=robust))
                snapshots[rho].append((stage,step,active,E.copy(),mins.copy()))
                print(f"rho={rho:g} stage={stage} step={step} groups={active} "
                      f"minima={len(mins)} unique={unique} "
                      f"distinct={distinct:.2%} recovery={robust:.2%}",flush=True)
        for rho,m in models.items():
            np.savez(out/f"state_rho_{rho:g}_stage{stage}.npz",
                     weights=m.w,consolidation=m.s,centers=m.c,groups=groups)
    with open(out/"summary.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    xs=np.linspace(-2.3,2.3,a.grid_size)
    X,Y=np.meshgrid(xs,xs)
    for rho in rhos:
        Es=[snap[3] for snap in snapshots[rho]]
        lo=min(e.min() for e in Es);hi=max(e.max() for e in Es)
        fig,axes=plt.subplots(5,3,figsize=(13,19),constrained_layout=True)
        for ax,(stage,step,active,E,mins) in zip(axes.flat,snapshots[rho]):
            ax.contourf(X,Y,E,levels=np.linspace(lo,hi,40),cmap="viridis",
                        extend="both")
            ax.scatter(groups[:active,0],groups[:active,1],
                       marker="x",s=24,c="red",linewidths=1)
            if len(mins):ax.scatter(mins[:,0],mins[:,1],s=16,
                                   c="cyan",edgecolors="black",linewidths=.3)
            ax.set(xlim=(-2.3,2.3),ylim=(-2.3,2.3),
                   title=f"Stage {stage} | groups={active} | minima={len(mins)}\\nstep {step}")
            ax.set_aspect("equal")
        fig.suptitle(f"Input-driven Hebbian mixture: rho={rho:g} | consolidation={a.consolidation_mode}")
        fig.savefig(out/f"evolution_rho_{rho:g}_15.png",dpi=140)
        plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for rho in rhos:
        rr=[r for r in records if r["rho"]==rho]
        steps=[r["step"] for r in rr]
        for ax,key in zip(axs,["minima","distinct_group_fraction","noisy_recovery"]):
            ax.plot(steps,[r[key] for r in rr],marker="o",label=f"rho={rho:g}")
    for ax,title in zip(axs,["Detected persistent minima",
                             "Fraction with unique attractor",
                             "Noisy recovery (uniquely assigned groups)"]):
        ax.set(title=title,xlabel="Training presentations")
        ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/"comparison_rho.png",dpi=170);plt.close(fig)
    print("Saved to",out.resolve())

if __name__=="__main__":
    main()
