"""20 input groups, 20 seeded candidate wells, d=1,2,4,16.
Clamped Hebbian-like training, followed by autonomous gradient-flow retrieval.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import minimize


def energy_grad(z, centers, weights, sigma, kappa):
    delta=z[None,:]-centers
    f=np.exp(-np.einsum('ij,ij->i',delta,delta)/(2*sigma*sigma))
    e=kappa*np.dot(z,z)/2-np.dot(weights,f)
    g=kappa*z+np.sum((weights*f)[:,None]*delta,axis=0)/(sigma*sigma)
    return e,g


def hessian(z,centers,weights,sigma,kappa):
    delta=z[None,:]-centers
    f=np.exp(-np.sum(delta*delta,axis=1)/(2*sigma*sigma))
    return kappa*np.eye(z.size)+np.einsum('i,ijk->jk',weights*f,np.eye(z.size)[None,:,:]/sigma**2-delta[:,:,None]*delta[:,None,:]/sigma**4)


def centers_for(d,n,rng):
    if d==1:return np.linspace(-2,2,n)[:,None]
    # Sphere-based centers: avoids artificial explosion of pairwise distances with d.
    pool=rng.normal(size=(3500,d));pool/=np.linalg.norm(pool,axis=1,keepdims=True)
    pool*=2
    selected=[0];nearest=np.sum((pool-pool[0])**2,axis=1)
    for _ in range(n-1):
        i=int(np.argmax(nearest));selected.append(i)
        nearest=np.minimum(nearest,np.sum((pool-pool[i])**2,axis=1))
    return pool[selected]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--trials',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',default='results/compare_20')
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    dims=[1,2,4,16,32];n=20
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for d,ax in zip(dims,axes.flat):
        centers=centers_for(d,n,rng)
        D=cdist(centers,centers);np.fill_diagonal(D,np.inf)
        spacing=float(np.min(D))
        sigma=.30*spacing
        kappa=.002
        weights=np.full(n,.65)
        # Balanced training: every input group is presented equally often.
        for t in range(args.steps):
            group=t%n
            u=centers[group]+rng.normal(0,.08*sigma,size=d)
            f=np.exp(-np.sum((centers-u)**2,axis=1)/(2*sigma**2))
            weights=(1-.0003)*weights+.009*f*f
        minima=[]
        for c in centers:
            r=minimize(lambda z:energy_grad(z,centers,weights,sigma,kappa),c,jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-12,'gtol':1e-9})
            if np.linalg.norm(r.jac)<1e-5 and np.linalg.eigvalsh(hessian(r.x,centers,weights,sigma,kappa)).min()>1e-6 and not any(np.linalg.norm(r.x-m)<1e-3 for m in minima):
                minima.append(r.x)
        minima=np.array(minima).reshape(-1,d)
        if not len(minima):continue
        DD=cdist(minima,minima);np.fill_diagonal(DD,np.inf)
        nearest=np.min(DD,axis=1)
        energies=np.array([energy_grad(z,centers,weights,sigma,kappa)[0] for z in minima])
        # Directional barrier estimate along straight paths to nearest neighbor.
        # Upper bound on the true minimum-path barrier, not an exact escape barrier.
        barriers=[]; widths=[];ratios=[];curvatures=[]
        for i,z in enumerate(minima):
            j=int(np.argmin(DD[i]));target=minima[j]
            line=z[None,:]+np.linspace(0,1,161)[:,None]*(target-z)[None,:]
            es=np.array([energy_grad(q,centers,weights,sigma,kappa)[0] for q in line])
            barrier=max(0.,float(np.max(es)-energies[i]))
            H=hessian(z,centers,weights,sigma,kappa)
            direction=(target-z)/nearest[i]
            directional_curvature=max(float(direction@H@direction),1e-12)
            # Harmonic approximation to distance from minimum to barrier energy.
            width=np.sqrt(2*barrier/directional_curvature)
            barriers.append(barrier);widths.append(width)
            ratios.append(nearest[i]/(2*width) if width>0 else np.nan)
            curvatures.append(np.linalg.eigvalsh(H).min())
        # Retrieval: noisy input is used to INITIALIZE the state, not to clamp it.
        # This tests local basin recovery, not generalization to unseen semantic inputs.
        correct=0;total=0
        for g in range(n):
            intended=int(np.argmin(np.linalg.norm(minima-centers[g],axis=1)))
            for _ in range(args.trials):
                initial=centers[g]+rng.normal(0,.20*spacing,size=d)
                r=minimize(lambda z:energy_grad(z,centers,weights,sigma,kappa),initial,jac=True,method='L-BFGS-B',options={'maxiter':150})
                selected=int(np.argmin(np.linalg.norm(minima-r.x,axis=1)))
                correct+=(selected==intended)
                total+=1
        ratio=np.asarray(ratios)
        row=dict(d=d,input_groups=n,candidate_wells=n,detected_minima=len(minima),min_spacing=spacing,
                 median_nearest_distance=float(np.median(nearest)),median_width=float(np.median(widths)),
                 median_separation_to_2width=float(np.nanmedian(ratio)),
                 median_line_barrier=float(np.median(barriers)),min_line_barrier=float(np.min(barriers)),
                 min_hessian_eigenvalue=float(np.min(curvatures)),noisy_retrieval_accuracy=correct/total)
        rows.append(row)
        if d==1:
            xs=np.linspace(-2.3,2.3,1200)
            ys=[energy_grad(np.array([x]),centers,weights,sigma,kappa)[0] for x in xs]
            ax.plot(xs,ys);ax.scatter(minima[:,0],energies,s=12)
            ax.set(xlabel='internal state z',ylabel='energy')
        elif d==2:
            xs=np.linspace(-2.6,2.6,110);xx,yy=np.meshgrid(xs,xs)
            vals=np.array([energy_grad(np.array([x,y]),centers,weights,sigma,kappa)[0] for x,y in zip(xx.ravel(),yy.ravel())]).reshape(xx.shape)
            ax.contourf(xx,yy,vals,levels=25)
            ax.scatter(minima[:,0],minima[:,1],s=12,c='red')
            ax.set(xlabel='z1',ylabel='z2')
        else:
            # Show one path between two closest minima; not the whole landscape.
            i,j=np.unravel_index(np.argmin(DD),DD.shape)
            ts=np.linspace(-.3,1.3,350)
            zz=minima[i][None,:]+ts[:,None]*(minima[j]-minima[i])[None,:]
            ax.plot(ts,[energy_grad(z,centers,weights,sigma,kappa)[0] for z in zz])
            ax.set(xlabel='position along closest-minima line',ylabel='energy')
        ax.set_title(f'd={d}: {len(minima)} minima, retrieval={correct/total:.1%}')
        np.savez(out/f'd{d}.npz',centers=centers,weights=weights,minima=minima,barriers=barriers,widths=widths,nearest_distances=nearest,ratios=ratios,sigma=sigma)
        print(f'd={d}: minima={len(minima)}, barrier={np.median(barriers):.4f}, separation/2width={np.nanmedian(ratio):.3f}, retrieval={correct/total:.1%}',flush=True)
    fig.tight_layout();fig.savefig(out/'landscapes.png',dpi=160);plt.close(fig)
    with open(out/'summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axs=plt.subplots(1,3,figsize=(13,3.7))
    labels=[str(r['d']) for r in rows]
    for ax,key,title in zip(axs,['median_separation_to_2width','median_line_barrier','noisy_retrieval_accuracy'],['Separation / (2 × estimated width)','Median straight-line barrier','Noisy initialization recovery']):
        ax.bar(labels,[r[key] for r in rows]);ax.set(xlabel='dimension d',title=title)
        if key=='noisy_retrieval_accuracy':ax.set_ylim(0,1)
    fig.tight_layout();fig.savefig(out/'diagnostics.png',dpi=160);plt.close(fig)
    print('Saved',out)

if __name__=='__main__':main()
