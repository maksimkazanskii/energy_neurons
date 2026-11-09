import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def energy_grad_hessian(z, centers, weights, sigma, kappa):
    delta = z[None, :] - centers
    r2 = np.sum(delta**2, axis=1)
    f = np.exp(-r2/(2*sigma**2))
    E = .5*kappa*np.dot(z,z) - np.dot(weights,f)
    grad = kappa*z + np.sum((weights*f)[:,None]*delta,axis=0)/sigma**2
    hess = kappa*np.eye(z.size) + np.sum((weights*f)[:,None,None]*(np.eye(z.size)[None,:,:]/sigma**2 - delta[:,:,None]*delta[:,None,:]/sigma**4),axis=0)
    return E,grad,hess


def make_centers(d, n, rng):
    if d == 1:
        return np.linspace(-2,2,n)[:,None]
    # Greedy farthest-point sampling to keep wells separated
    candidates = rng.uniform(-2,2,(6000,d))
    chosen=[candidates[0]]
    nearest=np.sum((candidates-chosen[0])**2,axis=1)
    for _ in range(n-1):
        idx=np.argmax(nearest)
        chosen.append(candidates[idx])
        nearest=np.minimum(nearest,np.sum((candidates-candidates[idx])**2,axis=1))
    return np.array(chosen)


def locate_minima(centers,weights,sigma,kappa):
    found=[]
    for c in centers:
        result=minimize(lambda z: energy_grad_hessian(z,centers,weights,sigma,kappa)[:2],c,jac=True,method='BFGS',options={'gtol':1e-8,'maxiter':200})
        z=result.x
        e,g,H=energy_grad_hessian(z,centers,weights,sigma,kappa)
        if np.linalg.norm(g)<1e-5 and np.linalg.eigvalsh(H).min()>1e-6 and not any(np.linalg.norm(z-p)<1e-3 for p in found):
            found.append(z)
    return np.array(found).reshape(-1,centers.shape[1])


def analyze(centers,weights,sigma,kappa):
    minima=locate_minima(centers,weights,sigma,kappa)
    if not len(minima):return minima,[],[]
    e=np.array([energy_grad_hessian(p,centers,weights,sigma,kappa)[0] for p in minima])
    curvature=np.array([np.linalg.eigvalsh(energy_grad_hessian(p,centers,weights,sigma,kappa)[2]).min() for p in minima])
    # Straight-line path maximum is a barrier proxy, not the true lowest escape barrier in d>1.
    barriers=[]
    for i,p in enumerate(minima):
        nearest=np.argsort(np.linalg.norm(minima-p,axis=1))[1:4]
        proxies=[]
        for j in nearest:
            path=p[None,:]+np.linspace(0,1,101)[:,None]*(minima[j]-p)[None,:]
            peak=max(energy_grad_hessian(q,centers,weights,sigma,kappa)[0] for q in path)
            proxies.append(peak-e[i])
        barriers.append(min(proxies) if proxies else np.nan)
    return minima,np.array(barriers),curvature


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='results/multidim')
    ap.add_argument('--steps',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    dims=[1,2,5,10]; n=20; groups=10
    snapshots=[0,args.steps//4,args.steps//2,args.steps]
    fig,axes=plt.subplots(2,2,figsize=(13,10))
    fig2,axs2=plt.subplots(2,2,figsize=(13,9))
    report=[]
    for ax,ax2,d in zip(axes.flat,axs2.flat,dims):
        centers=make_centers(d,n,rng)
        distances=cdist(centers,centers);np.fill_diagonal(distances,np.inf)
        spacing=distances.min()
        sigma=.30*spacing
        kappa=.002
        # Pre-existing 20 candidate wells; 10 input groups deepen a subset.
        weights=np.ones(n)*.65
        group_ids=rng.choice(n,groups,replace=False)
        snap={0:weights.copy()}
        for t in range(1,args.steps+1):
            g=rng.choice(group_ids)
            u=centers[g]+rng.normal(0,.08*sigma,size=d)
            phi=np.exp(-np.sum((centers-u)**2,axis=1)/(2*sigma**2))
            weights=(1-0.0003)*weights+.009*phi**2
            if t in snapshots:snap[t]=weights.copy()
        minima,barriers,curvature=analyze(centers,weights,sigma,kappa)
        report.append((d,len(minima),float(np.nanmin(barriers)) if len(barriers) else np.nan,float(np.nanmedian(barriers)) if len(barriers) else np.nan,float(np.min(curvature)) if len(curvature) else np.nan))
        if d==1:
            x=np.linspace(-2.3,2.3,900)
            for t,w in snap.items():
                y=np.array([energy_grad_hessian(np.array([v]),centers,w,sigma,kappa)[0] for v in x])
                ax.plot(x,y,label=f'{t} steps')
            ax.scatter(minima[:,0], [energy_grad_hessian(z,centers,weights,sigma,kappa)[0] for z in minima],s=10,c='black',zorder=5)
            ax.set(xlabel='state z',ylabel='energy E(z)')
        elif d==2:
            xx=np.linspace(-2.5,2.5,130); X,Y=np.meshgrid(xx,xx)
            Z=np.array([energy_grad_hessian(np.array([a,b]),centers,weights,sigma,kappa)[0] for a,b in zip(X.ravel(),Y.ravel())]).reshape(X.shape)
            ax.contourf(X,Y,Z,levels=30,cmap='viridis')
            ax.scatter(minima[:,0],minima[:,1],c='red',s=13,label='minima')
            ax.scatter(centers[group_ids,0],centers[group_ids,1],marker='x',c='white',s=40,label='input groups')
            ax.set(xlabel='z₁',ylabel='z₂')
        else:
            # 1D cross-section through one active well along nearest-neighbor direction
            i=group_ids[0];j=np.argmin(distances[i]);a=centers[i];b=centers[j];v=(b-a)/np.linalg.norm(b-a)
            s=np.linspace(-.4,1.4,300)
            for t,w in snap.items():
                y=np.array([energy_grad_hessian(a+q*(b-a),centers,w,sigma,kappa)[0] for q in s])
                ax.plot(s,y,label=f'{t} steps')
            ax.set(xlabel='position along two-well slice',ylabel='energy')
        ax.set_title(f'd={d}: {len(minima)} detected minima')
        if d!=2:ax.legend(fontsize=8)
        # Individual valley depth proxy before and after
        for t,w in [(0,snap[0]),(args.steps,snap[args.steps])]:
            mi,ba,cu=analyze(centers,w,sigma,kappa)
            ax2.scatter(np.full(len(ba),t)+rng.normal(0,args.steps*.013,len(ba)),ba,s=14,alpha=.65,label=f'{t} steps')
        ax2.set(title=f'd={d}: line-path barrier proxy',xlabel='training step',ylabel='barrier proxy ΔE')
        ax2.legend(fontsize=8)
        np.savez(out/f'd{d}.npz',centers=centers,weights=weights,group_ids=group_ids,minima=minima,barrier_proxy=barriers,min_hessian_eigenvalue=curvature,sigma=sigma)
    fig.tight_layout();fig.savefig(out/'landscapes.png',dpi=170)
    fig2.tight_layout();fig2.savefig(out/'barrier_proxies.png',dpi=170)
    with (out/'summary.csv').open('w') as f:
        f.write('d,detected_minima,min_barrier_proxy,median_barrier_proxy,min_hessian_eigenvalue\n')
        for row in report:f.write(','.join(str(v) for v in row)+'\n')
    print('d | minima | min barrier proxy | median barrier proxy | min Hessian eigenvalue')
    for row in report:print('%2d | %2d | %.4f | %.4f | %.4f'%row)
    print('Saved to',out)

if __name__=='__main__':main()
