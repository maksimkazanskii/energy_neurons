#!/usr/bin/env python3
"""Fashion-MNIST pilot, matched MLP/fixed/Hebbian energy models."""
import argparse, copy, csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Bank(nn.Module):
    def __init__(self,n,d,m,strength,ratio,kappa=0.,gamma=1.2):
        super().__init__(); self.m=m; self.d=d; self.kappa=kappa; self.gamma=gamma; self.ratio=ratio; self.strength=strength
        self.register_buffer('centers',torch.zeros(n,m,d))
        self.register_buffer('sigma',torch.ones(n,1))
        self.register_buffer('weights',torch.full((n,m),strength/m))
        self.register_buffer('step_cap',torch.ones(n))
    def refresh(self):
        self.step_cap.copy_(1/(self.kappa+self.gamma+self.weights.sum(-1)/self.sigma[:,0].square()))
    @torch.no_grad()
    def initialize(self,u):
        # Deterministic farthest-point sampling of training cues, shared initial dictionary.
        for i in range(len(self.weights)):
            pts=u[:,i]; chosen=[(i*7919)%len(pts)]
            dist=(pts-pts[chosen[0]]).square().sum(-1)
            for _ in range(1,self.m):
                j=int(dist.argmax()); chosen.append(j); dist=torch.minimum(dist,(pts-pts[j]).square().sum(-1))
            c=pts[chosen]; sep=torch.cdist(c,c); sep.fill_diagonal_(float('inf'))
            spacing=sep.min().item()
            if spacing<=1e-6: raise ValueError('Insufficient distinct training cues')
            self.centers[i].copy_(c)
            nearest=torch.cdist(pts,c).min(-1).values
            coverage_sigma=float(torch.quantile(nearest,0.75))/2.0
            self.sigma[i].fill_(max(spacing*self.ratio,coverage_sigma,1e-6))
            # Scale depth with bandwidth squared to preserve local curvature.
            self.weights[i].fill_(self.strength*self.sigma[i,0].square().item())
        self.refresh()
        return None
    def phi(self,z):
        q=(z.unsqueeze(-2)-self.centers)/self.sigma[...,None]
        return torch.exp(-.5*q.square().sum(-1))
    # Fixed spatial cutoff: only active centers within four bandwidths.
    def grad(self,z):
        delta=z.unsqueeze(-2)-self.centers
        inv_var=self.sigma.reciprocal().square()
        q=delta.square().sum(-1)*inv_var
        active=(q<=16.0)&(self.weights>0)
        # Dense masked kernel avoids dynamic indexing in the autograd hot path.
        phi=torch.exp(-.5*q)*active
        g=((self.weights*phi).unsqueeze(-1)*delta).sum(-2)*inv_var
        return g+self.kappa*z if self.kappa else g
    def energy(self,z):
        q=((z.unsqueeze(-2)-self.centers)/self.sigma[...,None]).square().sum(-1)
        # Shift truncated wells to zero at the boundary for continuous energy.
        phi=(torch.exp(-.5*q)-math.exp(-8.0)).clamp_min(0)
        return .5*self.kappa*z.square().sum(-1)-(self.weights*phi).sum(-1)
    def relax(self,u,steps,dt):
        z=u; step=self.step_cap.clamp(max=dt)[...,None]
        if steps:
            z=z-step*self.grad(z)
        for _ in range(1,steps): z=z-step*(self.grad(z)+self.gamma*(z-u))
        return z
    @torch.no_grad()
    def count_minima(self):
        # Center-seeded mean shift; certify detected stationary points by Hessian.
        # Diagnostic of the original smooth Gaussian landscape (not the truncated field).
        # Not an exhaustive enumeration of all minima.
        counts=[]
        for i in range(len(self.weights)):
            active=self.weights[i]>0; c=self.centers[i,active].double(); w=self.weights[i,active].double(); s=self.sigma[i,0].double(); z=c.clone()
            for _ in range(300):
                delta=z[:,None]-c; logp=w.log()[None]-.5*delta.square().sum(-1)/s.square()
                p=logp.softmax(-1); new=p@c
                if (new-z).norm(dim=-1).max()<1e-9: z=new; break
                z=new
            delta=z[:,None]-c; wf=w*torch.exp(-.5*delta.square().sum(-1)/s.square()); mass=wf.sum(-1)
            g=(wf[...,None]*delta).sum(1)/s.square()
            H=mass[:,None,None]*torch.eye(self.d,dtype=c.dtype)/s.square()-torch.einsum('km,kmd,kme->kde',wf,delta,delta)/s.pow(4)
            good=(g.norm(dim=-1)<1e-6)&(torch.linalg.eigvalsh(H)[:,0]>1e-8)
            unique=[]
            for v in z[good]:
                if all((v-q).norm()>max(1e-5,float(s)*.01) for q in unique): unique.append(v)
            counts.append(len(unique))
        return counts
    @torch.no_grad()
    def adapt(self,u,a):
        if self.centers.shape[1]<a.max_basis:
            pad=a.max_basis-self.centers.shape[1]; self.centers=F.pad(self.centers,(0,0,0,pad)); self.weights=F.pad(self.weights,(0,pad))
        for _ in range(a.hebb_passes):
            for batch in u.split(a.batch_size):
                z=self.relax(batch,a.steps,a.step_size)
                for x,post_state in zip(batch,z):
                    active=self.weights>0; free=~active
                    dist=(x[:,None]-self.centers).norm(dim=-1).masked_fill(~active,float('inf'))
                    allocate=(dist.min(-1).values>a.novelty*self.sigma[:,0]) & free.any(-1)
                    i=allocate.nonzero().flatten(); j=free.long().argmax(-1)[i]
                    self.centers[i,j]=x[i]; self.weights[i,j]=a.initial_weight*self.sigma[i,0].square()
                    # Recompute after allocation so newly created centers participate.
                    q=(x[:,None]-self.centers).square().sum(-1)/self.sigma.square()
                    i,j=((q<=16.0)&(self.weights>0)).nonzero(as_tuple=True)
                    self.weights.mul_(1-a.decay)
                    pre=torch.exp(-.5*q[i,j])
                    post_q=(post_state[i]-self.centers[i,j]).square().sum(-1)/self.sigma[i,0].square()
                    post=torch.exp(-.5*post_q)*(post_q<=16.0)
                    self.weights[i,j]=torch.minimum(self.weights[i,j]+a.hebb_eta*self.sigma[i,0].square()*pre*((1-a.rho)*post+a.rho*pre), torch.maximum(self.weights[i,j],torch.full_like(pre,a.max_weight)))
                self.refresh()

class Net(nn.Module):
    def __init__(self,a,energy):
        super().__init__(); self.a=a; self.energy_ready=False
        self.stem=nn.Linear(784,64); self.stem_norm=nn.LayerNorm(64)
        self.projections=nn.ModuleList([nn.Linear(64,32),nn.Linear(32,32)])
        self.norms=nn.ModuleList([nn.LayerNorm(32),nn.LayerNorm(32)])
        self.head=nn.Linear(32,10)
        self.banks=nn.ModuleList([Bank(32,d,a.wells,a.strength,a.sigma_ratio,gamma=a.gamma) for d in (64,32)]) if energy else nn.ModuleList()
    def stem_forward(self,x): return torch.tanh(.6*self.stem_norm(self.stem(x)))
    def vectors(self,h): return h[:,None,:].expand(-1,32,-1)
    def layer(self,h,i):
        p=self.projections[i]
        if not self.banks or not self.energy_ready or self.a.alpha==0: v=p(h)
        else:
            u=self.vectors(h); z=self.banks[i].relax(u,self.a.steps,self.a.step_size)
            v=(((1-self.a.alpha)*u+self.a.alpha*z)*p.weight).sum(-1)+p.bias
        return torch.tanh(.6*self.norms[i](v))
    def forward(self,x):
        h=self.stem_forward(x)
        for i in range(2): h=self.layer(h,i)
        return self.head(h)
    @torch.no_grad()
    def update_banks(self,x,initialize=False):
        self.energy_ready=True
        h=torch.cat([self.stem_forward(t) for t in x.split(self.a.batch_size)])
        for i,b in enumerate(self.banks):
            cpu=copy.deepcopy(b).cpu(); cues=self.vectors(h).cpu()
            if initialize: cpu.initialize(cues)
            else: cpu.adapt(cues,self.a)
            self.banks[i]=cpu.to(x.device)
            h=torch.cat([self.layer(t,i) for t in h.split(self.a.batch_size)])

    @torch.no_grad()
    def diagnostics(self,x):
        h=self.stem_forward(x); result=[]
        for i,b in enumerate(self.banks):
            u=self.vectors(h); z=b.relax(u,self.a.steps,self.a.step_size)
            q=((u.unsqueeze(-2)-b.centers)/b.sigma[...,None]).square().sum(-1)
            nearest=q.masked_fill(b.weights<=0,float('inf')).min(-1).values.sqrt()
            delta=(z-u).norm(dim=-1)
            result.append(dict(layer=i+1,dimension=b.d,sigma=float(b.sigma.mean()),coverage=float((nearest<=4).float().mean()),nearest_sigma=float(nearest.mean()),relative_displacement=float((delta/u.norm(dim=-1).clamp_min(1e-8)).mean()),relative_output_displacement=float(((self.a.alpha*(z-u)*self.projections[i].weight).sum(-1)).norm()/self.projections[i](h).norm().clamp_min(1e-8))))
            h=self.layer(h,i)
        return result

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)
    elif device.type=='mps': torch.mps.synchronize()

@torch.no_grad()
def accuracy(model,x,y,batch):
    model.eval(); return sum(int((model(t).argmax(-1)==v).sum()) for t,v in zip(x.split(batch),y.split(batch)))/len(y)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run(a,seed,mode,data,device,initial,bank_state):
    x,y,xv,yv,xt,yt=data; out=Path(a.out)/f'seed_{seed}'/mode; out.mkdir(parents=True,exist_ok=True)
    model=Net(a,mode!='mlp').to(device); model.load_state_dict(initial,strict=False)

    opt=torch.optim.Adam(model.parameters(),lr=a.lr); rows=[]; train_s=adapt_s=0.; best=-1.; best_state=None; minima_cache=None
    for epoch in range(1,a.epochs+1):
        if mode!='mlp' and epoch==a.warmup+1:
            start=time.perf_counter(); model.eval()
            model.update_banks(x[:a.init_samples],initialize=True); sync(device)
            adapt_s+=time.perf_counter()-start
        model.train(); sync(device); start=time.perf_counter(); correct=0; loss_sum=0.
        order=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch)).to(device)
        for ids in order.split(a.batch_size):
            opt.zero_grad(set_to_none=True); logits=model(x[ids]); loss=F.cross_entropy(logits,y[ids]); loss.backward(); opt.step()
            correct+=int((logits.detach().argmax(-1)==y[ids]).sum()); loss_sum+=float(loss.detach())*len(ids)
        sync(device); train_s+=time.perf_counter()-start
        if mode=='hebbian' and model.energy_ready and epoch>=a.hebb_epoch and (epoch-a.hebb_epoch)%a.hebb_interval==0:
            start=time.perf_counter(); model.eval()
            ids=order[:min(a.hebb_samples,len(y))]; model.update_banks(x[ids]); sync(device); adapt_s+=time.perf_counter()-start
        if model.energy_ready:
            diag=model.diagnostics(xv[:a.batch_size])
            if minima_cache is None or (mode=='hebbian' and epoch>=a.hebb_epoch and (epoch-a.hebb_epoch)%a.hebb_interval==0):
                minima_cache=[copy.deepcopy(b).cpu().count_minima() for b in model.banks]
            with (out/'diagnostics.jsonl').open('a') as f: f.write(json.dumps(dict(epoch=epoch,layers=diag))+'\n')
        va=accuracy(model,xv,yv,a.batch_size)
        if va>best:
            best=va; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict()); best_ready=model.energy_ready
        row=dict(epoch=epoch,train_online_acc=correct/len(y),val_acc=va,loss=loss_sum/len(y),active_centers=sum(int((b.weights>0).sum()) for b in model.banks if model.energy_ready),train_seconds=train_s,adapt_seconds=adapt_s)
        for i in range(2):
            row[f'centers_l{i+1}']=int((model.banks[i].weights>0).sum()) if model.energy_ready else 0
            row[f'minima_l{i+1}']=sum(minima_cache[i]) if model.energy_ready else 0
        rows.append(row); write_csv(out/'history.csv',rows)
        print(f'{mode:7s} seed={seed} epoch={epoch:3d}/{a.epochs} train={100*correct/len(y):5.2f}% val={100*va:5.2f}% '
              f'L1 C/M={row["centers_l1"]}/{row["minima_l1"]} L2 C/M={row["centers_l2"]}/{row["minima_l2"]} '
              f'time={train_s+adapt_s:.1f}s',flush=True)

    torch.save(model.state_dict(),out/'final.pt'); torch.save(best_state,out/'best_val.pt'); (out/'checkpoint_metadata.json').write_text(json.dumps(dict(final_energy_ready=model.energy_ready,best_energy_ready=best_ready)))
    tr=accuracy(model,x,y,a.batch_size); te=accuracy(model,xt,yt,a.batch_size)
    batch=xt[:a.batch_size]; times=[]
    with torch.no_grad():
        for i in range(25):
            sync(device); t=time.perf_counter(); model(batch); sync(device)
            if i>=5: times.append(time.perf_counter()-t)
    minima=[v for counts in (minima_cache or []) for v in counts]
    result=dict(seed=seed,mode=mode,train_acc=tr,val_acc=rows[-1]['val_acc'],test_acc=te,best_val_acc=best,best_val_epoch=best_epoch,train_seconds=train_s,adapt_seconds=adapt_s,total_training_seconds=train_s+adapt_s,inference_ms_per_sample=1000*float(np.median(times))/len(batch),active_centers=rows[-1]['active_centers'],detected_minima=sum(minima),minima_per_neuron_mean=float(np.mean(minima)) if minima else 0.,trainable_params=sum(p.numel() for p in model.parameters()),storage_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()))
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(f'FINAL {mode} seed={seed} test={100*te:.2f}% centers={result["active_centers"]} minima={sum(minima)} time={train_s+adapt_s:.1f}s',flush=True); return result

def main():
    p=argparse.ArgumentParser()
    for name,value in dict(epochs=50,warmup=5,batch_size=128,wells=4,max_basis=16,steps=8,hebb_epoch=10,hebb_interval=5,hebb_passes=1,hebb_samples=1000,init_samples=1024,threads=1,train_limit=0).items(): p.add_argument('--'+name.replace('_','-'),type=int,default=value)
    for name,value in dict(alpha=.25,lr=.001,strength=1.,sigma_ratio=.30,step_size=.20,gamma=.3,hebb_eta=.00005,rho=.95,novelty=4.,decay=.0001,max_weight=100.,initial_weight=.001).items(): p.add_argument('--'+name.replace('_','-'),type=float,default=value)
    p.add_argument('--seeds',default='0,1,2'); p.add_argument('--models',default='mlp,fixed,hebbian'); p.add_argument('--device',default='auto',choices=['auto','cpu','cuda','mps']); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/fashion_energy_pilot'); a=p.parse_args()
    if not 0<=a.warmup<a.epochs or a.gamma<=0 or a.strength<=0: p.error('Require 0 <= warmup < epochs and positive gamma/strength')
    if a.wells<2 or a.max_basis<a.wells or a.hebb_interval<1 or a.init_samples<a.wells: p.error('Invalid bank configuration')
    torch.set_num_threads(a.threads); device=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    from torchvision.datasets import FashionMNIST
    train=FashionMNIST(a.data,train=True,download=True); test=FashionMNIST(a.data,train=False,download=True)
    xx=train.data.flatten(1).float()/255.; yy=train.targets; xt=test.data.flatten(1).float()/255.; yt=test.targets
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); (root/'config.json').write_text(json.dumps(vars(a),indent=2)); results=[]
    for seed in map(int,a.seeds.split(',')):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        order=torch.randperm(len(yy),generator=torch.Generator().manual_seed(seed)); ti,vi=order[:50000],order[50000:]
        if a.train_limit: ti=ti[:a.train_limit]
        x=xx[ti]; mean=x.mean(); std=x.std().clamp_min(1e-6)
        data=tuple(t.to(device) for t in ((x-mean)/std,yy[ti],(xx[vi]-mean)/std,yy[vi],(xt-mean)/std,yt))
        base=Net(a,False); initial=copy.deepcopy(base.state_dict()); bank_state=None
        for mode in a.models.split(','):
            if mode not in ('mlp','fixed','hebbian'): p.error('Unknown model '+mode)
            results.append(run(a,seed,mode,data,device,initial,bank_state)); write_csv(root/'summary.csv',results)
    for mode in a.models.split(','):
        vals=[100*r['test_acc'] for r in results if r['mode']==mode]; print(f'{mode}: {np.mean(vals):.2f} +/- {np.std(vals,ddof=1) if len(vals)>1 else float("nan"):.2f}% (n={len(vals)})')
if __name__=='__main__': main()
