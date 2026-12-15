#!/usr/bin/env python3
"""Matched MLP / fixed energy neurons on Two Spirals. CPU, FP32."""
import argparse, csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Same data generator as the original pilot.
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_spirals(n_per_class=500, turns=2.0,
                 noise=0.08, seed=0):
    rng = np.random.default_rng(seed)

    t = np.linspace(0.15, 1.0, n_per_class)
    angle = 2 * np.pi * turns * t
    r = 1.5 * t

    a = np.stack([
        r * np.cos(angle),
        r * np.sin(angle)
    ], axis=1)

    b = -a

    x = np.concatenate([a, b])
    x += rng.normal(0, noise, (2*n_per_class, 2))

    y = np.repeat([0, 1], n_per_class)

    p = rng.permutation(len(y))

    return (
        torch.tensor(x[p], dtype=torch.float32),
        torch.tensor(y[p], dtype=torch.long)
    )

class Bank(nn.Module):
    def __init__(self,n,m,strength,ratio,kappa=0.,gamma=1.2):
        super().__init__(); self.m=m; self.kappa=kappa; self.gamma=gamma
        self.register_buffer('centers',torch.zeros(n,m))
        self.register_buffer('sigma',torch.zeros(n,1))
        self.register_buffer('weights',torch.full((n,m),strength/m))
        self.register_buffer('step_cap',torch.zeros(n))
        self.ratio=ratio
    @torch.no_grad()
    def initialize(self,u,hebb=False,a=None):
        lo=torch.quantile(u,.1,dim=0); hi=torch.quantile(u,.9,dim=0)
        mid=(lo+hi)/2; span=(hi-lo).clamp_min(.3)
        self.centers.copy_(mid[:,None]+span[:,None]*torch.linspace(-.5,.5,self.m))
        spacing=span/(self.m-1)
        # Narrow enough for distinct wells; verify rather than assume.
        for attempt in range(12):
            self.sigma.copy_((spacing*self.ratio*.8**attempt)[:,None])
            c=self.centers; s=self.sigma
            # Positive derivative to the right and negative to the left of
            # every center certifies at least one local minimum per interval.
            left=c-s*.5; right=c+s*.5
            def grad_at(z):
                d=z[:,:,None]-c[:,None,:]; q=d/s[:,:,None]
                return self.kappa*z+(self.weights[:,None,:]*torch.exp(-.5*q.square())*q/s[:,:,None]).sum(-1)
            if ((grad_at(left)<0)&(grad_at(right)>0)).all(): break
        else: raise RuntimeError('Could not certify distinct minima')
        if hebb:
            # Local pre/post reinforcement on a fixed dictionary; no labels or BP.
            for _ in range(a.hebb_passes):
                for batch in u.split(a.batch_size):
                    self.step_cap.copy_(1/(self.kappa+self.gamma+self.weights.sum(-1)/self.sigma[:,0].square()))
                    z=self.relax(batch,a.steps,a.step_size)
                    pre=torch.exp(-.5*((batch[...,None]-self.centers)/self.sigma).square())
                    post=torch.exp(-.5*((z[...,None]-self.centers)/self.sigma).square())
                    self.weights.add_(a.hebb_eta*(pre*((1-a.rho)*post+a.rho*pre)).mean(0))
                    self.weights.mul_(a.strength/self.weights.sum(-1,keepdim=True))
        # Conservative global Hessian bound for explicit gradient descent.
        self.step_cap.copy_(1/(self.kappa+self.gamma+self.weights.sum(-1)/self.sigma[:,0].square()))
        # Count actual negative-to-positive derivative crossings on a fine grid.
        grid=torch.linspace(-2.3,2.3,32769)
        g=self.grad(grid[:,None].expand(-1,c.shape[0]))
        counts=((g[:-1]<0)&(g[1:]>=0)).sum(0)
        if not (counts==self.m).all():
            raise RuntimeError(f'Expected {self.m} minima, grid found {counts.tolist()}')
        return counts.tolist()
    def grad(self,z):
        q=(z[...,None]-self.centers)/self.sigma
        return self.kappa*z+(self.weights*torch.exp(-.5*q.square())*q/self.sigma).sum(-1)
    def energy(self,z):
        q=(z[...,None]-self.centers)/self.sigma
        return .5*self.kappa*z.square()-(self.weights*torch.exp(-.5*q.square())).sum(-1)
    def relax(self,u,steps,dt):
        z=u; step=self.step_cap.clamp(max=dt)
        for _ in range(steps):
            z=z-step*(self.grad(z)+self.gamma*(z-u))
        return z

class Net(nn.Module):
    def __init__(self,n,m,a,mode):
        super().__init__(); self.n=n; self.m=m; self.a=a; self.mode=mode
        self.projections=nn.ModuleList([nn.Linear(2,n),nn.Linear(n,n)])
        self.norms=nn.ModuleList([nn.LayerNorm(n),nn.LayerNorm(n)])
        self.head=nn.Linear(n,2)
        self.banks=nn.ModuleList([Bank(n,m,a.strength,a.sigma_ratio) for _ in range(2)]) if m else nn.ModuleList()
    def cue(self,h,i): return torch.tanh(.6*self.norms[i](self.projections[i](h)))
    @torch.no_grad()
    def initialize(self,x):
        counts=[]
        if self.m:
            for i,b in enumerate(self.banks):
                u=self.cue(x,i); counts.extend(b.initialize(u,self.mode=='hebbian',self.a)); x=(1-self.a.alpha)*u+self.a.alpha*b.relax(u,self.a.steps,self.a.step_size)
        return counts
    def forward(self,x):
        for i in range(2):
            u=self.cue(x,i)
            x=(1-self.a.alpha)*u+self.a.alpha*self.banks[i].relax(u,self.a.steps,self.a.step_size) if self.m else u
        return self.head(x)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

@torch.no_grad()
def acc(model,x,y): return (model(x).argmax(-1)==y).float().mean().item()

def bytes_of(ts): return sum(t.numel()*t.element_size() for t in ts)

def run(a,n,m,seed,root,mode):
    seed_all(seed); x,y=make_spirals(a.train_per_class,a.turns,a.noise,seed+100); xt,yt=make_spirals(a.test_per_class,a.turns,a.noise,seed+200)
    model=Net(n,m,a,mode); prestart=time.perf_counter(); minima=model.initialize(x); initialization_s=time.perf_counter()-prestart; opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    name=f'w{n}_'+(f'{mode}_m{m}' if m else 'mlp')+f'_seed{seed}'; out=root/name; out.mkdir(exist_ok=True)
    print(f'\n{name}: minima={minima}',flush=True); rows=[]; training_s=0
    for ep in range(a.epochs+1):
        if ep:
            model.train(); start=time.perf_counter()
            for ix in torch.randperm(len(y)).split(a.batch_size):
                opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x[ix]),y[ix]); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
            training_s+=time.perf_counter()-start
        if ep%a.eval_every==0 or ep==a.epochs:
            model.eval(); tr=acc(model,x,y); te=acc(model,xt,yt); rows.append(dict(epoch=ep,train_acc=tr,test_acc=te,training_seconds=training_s)); print(f'{name} epoch={ep} train={tr:.3f} test={te:.3f}',flush=True)
    write_csv(out/'history.csv',rows); torch.save(model.state_dict(),out/'model.pt')
    model.eval(); batch=xt[:min(a.batch_size,len(xt))]
    with torch.inference_mode():
        for _ in range(10): model(batch)
        times=[]
        for _ in range(50):
            start=time.perf_counter(); model(batch); times.append(time.perf_counter()-start)
    params=list(model.parameters()); buffers=list(model.buffers()); opt_tensors=[v for state in opt.state.values() for v in state.values() if torch.is_tensor(v)]
    result=dict(width=n,mode=mode,initialization_seconds=initialization_s,minima_requested=m,minima_verified_min=min(minima,default=0),minima_verified_max=max(minima,default=0),seed=seed,train_acc=tr,test_acc=te,peak_observed_test_acc=max(r['test_acc'] for r in rows),trainable_params=sum(p.numel() for p in params),parameter_bytes=bytes_of(params),buffer_bytes=bytes_of(buffers),model_tensor_bytes=bytes_of(params+buffers),gradient_bytes=bytes_of([p.grad for p in params if p.grad is not None]),optimizer_tensor_bytes=bytes_of(opt_tensors),linear_macs=n*n+4*n,gaussian_evals=2*n*m*a.steps,relaxation_updates=2*n*a.steps if m else 0,training_seconds=training_s,inference_batch_size=len(batch),median_inference_batch_ms=1000*float(np.median(times)),min_step=min((float(b.step_cap.min().clamp(max=a.step_size)) for b in model.banks),default=0),max_step=max((float(b.step_cap.max().clamp(max=a.step_size)) for b in model.banks),default=0))
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
    if a.plots:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        g=torch.linspace(-1.7,1.7,120); xx,yy=torch.meshgrid(g,g,indexing='xy'); pts=torch.stack([xx.ravel(),yy.ravel()],-1)
        with torch.no_grad(): pred=torch.cat([model(t).softmax(-1)[:,1] for t in pts.split(256)]).reshape(120,120)
        fig,ax=plt.subplots(); ax.contourf(xx,yy,pred,levels=20,cmap='coolwarm'); ax.scatter(xt[:,0],xt[:,1],c=yt,s=3,cmap='coolwarm'); ax.set_title(name); fig.savefig(out/'boundary.png',dpi=150); plt.close(fig)
        if m:
            z=torch.linspace(-1.2,1.2,2000)[:,None].expand(-1,n)
            fig,axes=plt.subplots(2,n,figsize=(2*n,4),squeeze=False)
            for i,b in enumerate(model.banks):
                e=b.energy(z).detach();
                for j,ax in enumerate(axes[i]): ax.plot(z[:,j],e[:,j]); ax.set_title(f'L{i+1} N{j+1}')
            fig.tight_layout(); fig.savefig(out/'landscapes.png',dpi=150); plt.close(fig)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--widths',default='4,8,16'); p.add_argument('--minima',default='4,8,16'); p.add_argument('--seeds',default='0'); p.add_argument('--epochs',type=int,default=500); p.add_argument('--eval-every',type=int,default=10); p.add_argument('--train-per-class',type=int,default=500); p.add_argument('--test-per-class',type=int,default=500); p.add_argument('--turns',type=float,default=2.); p.add_argument('--noise',type=float,default=.08); p.add_argument('--alpha',type=float,default=.1); p.add_argument('--strength',type=float,default=.2); p.add_argument('--sigma-ratio',type=float,default=.2); p.add_argument('--steps',type=int,default=8); p.add_argument('--step-size',type=float,default=.04); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=.001); p.add_argument('--threads',type=int,default=1); p.add_argument('--plots',action='store_true'); p.add_argument('--out',default='results/spirals_corrected'); p.add_argument("--hebb-passes",type=int,default=5); p.add_argument("--hebb-eta",type=float,default=.035); p.add_argument("--rho",type=float,default=.95); a=p.parse_args();
    if a.hebb_passes<1 or a.hebb_eta<=0 or not 0<=a.rho<=1: p.error("Invalid Hebbian settings")
    widths=list(map(int,a.widths.split(','))); ms=list(map(int,a.minima.split(','))); seeds=list(map(int,a.seeds.split(',')))
    if min(widths)<1 or min(ms)<2 or not 0<a.sigma_ratio<=.25 or a.strength<=0 or a.steps<1 or a.step_size<=0 or not 0<=a.alpha<=1 or a.epochs<1: p.error('Invalid configuration')
    torch.set_num_threads(a.threads); root=Path(a.out); root.mkdir(parents=True,exist_ok=True); (root/'config.json').write_text(json.dumps(vars(a),indent=2)); results=[]
    for n in widths:
        for mode,m in [("mlp",0)]+[(mode,m) for m in ms for mode in ("fixed","hebbian")]:
            for seed in seeds:
                results.append(run(a,n,m,seed,root,mode)); write_csv(root/'summary.csv',results)
if __name__=='__main__': main()
