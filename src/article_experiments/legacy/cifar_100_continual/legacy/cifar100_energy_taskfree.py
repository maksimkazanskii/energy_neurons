#!/usr/bin/env python3
"""Task-free single-pass CIFAR-100, frozen ResNet-50."""
import argparse, copy, csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Bank(nn.Module):
    def __init__(self,n,d,m,strength,ratio,kappa=0.,gamma=1.2,coverage_factor=.5):
        super().__init__(); self.m=m; self.d=d; self.kappa=kappa; self.gamma=gamma; self.ratio=ratio; self.strength=strength; self.coverage_factor=coverage_factor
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
            coverage_sigma=float(torch.quantile(nearest,0.75))*self.coverage_factor
            self.sigma[i].fill_(max(spacing*self.ratio,coverage_sigma,1e-6))
            # Scale depth with bandwidth squared to preserve local curvature.
            self.weights[i].fill_(self.strength*self.sigma[i,0].square().item())
        self.refresh()
        return None
    def squared_distances(self,z):
        # [B,N,D] -> [N,B,D]; never materialize [B,N,M,D].
        zn=z.transpose(0,1)
        c=self.centers
        d2=zn.square().sum(-1,keepdim=True)+c.square().sum(-1)[:,None,:]-2*torch.bmm(zn,c.transpose(1,2))
        return d2.clamp_min(0).transpose(0,1)
    def phi(self,z):
        q=self.squared_distances(z)/self.sigma.square()
        return torch.exp(-.5*q)
    # Same 4-sigma cutoff and differentiable relaxation as Fashion-MNIST.
    def grad(self,z):
        inv_var=self.sigma.reciprocal().square()
        q=self.squared_distances(z)*inv_var
        active=(q<=16.0)&(self.weights>0)
        coeff=self.weights*torch.exp(-.5*q)*active
        weighted_centers=torch.bmm(coeff.transpose(0,1),self.centers).transpose(0,1)
        g=(coeff.sum(-1,keepdim=True)*z-weighted_centers)*inv_var
        return g+self.kappa*z if self.kappa else g
    def energy(self,z):
        q=self.squared_distances(z)/self.sigma.square()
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
            A=wf.sqrt()[...,None]*delta
            gram=A@A.transpose(-1,-2)
            min_eig=mass/s.square()-torch.linalg.eigvalsh(gram)[:,-1]/s.pow(4)
            good=(g.norm(dim=-1)<1e-6)&(min_eig>1e-8)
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
        self.stem=nn.Linear(a.input_dim,a.stem_dim); self.stem_norm=nn.LayerNorm(a.stem_dim)
        self.dropout=nn.Dropout(a.dropout)
        self.projections=nn.ModuleList([nn.Linear(a.stem_dim,a.width),nn.Linear(a.width,a.width)])
        self.norms=nn.ModuleList([nn.LayerNorm(a.width),nn.LayerNorm(a.width)])
        self.head=nn.Linear(a.width,100)
        self.banks=nn.ModuleList([Bank(a.width,d,a.wells,a.strength,a.sigma_ratio,gamma=a.gamma,coverage_factor=a.coverage_factor) for d in (a.stem_dim,a.width)]) if energy else nn.ModuleList()
    def stem_forward(self,x): return torch.tanh(.6*self.stem_norm(self.stem(x)))
    def vectors(self,h): return h[:,None,:].expand(-1,self.a.width,-1)
    def layer(self,h,i):
        p=self.projections[i]
        if not self.banks or not self.energy_ready or self.a.alpha==0: v=p(h)
        else:
            u=self.vectors(h); z=self.banks[i].relax(u,self.a.steps,self.a.step_size)
            v=(((1-self.a.alpha)*u+self.a.alpha*z)*p.weight).sum(-1)+p.bias
        return torch.tanh(.6*self.norms[i](v))
    def forward(self,x):
        h=self.dropout(self.stem_forward(x))
        for i in range(2): h=self.dropout(self.layer(h,i))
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
            q=b.squared_distances(u)/b.sigma.square()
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

class LinearProbe(nn.Module):
    def __init__(self,a):
        super().__init__(); self.head=nn.Linear(a.input_dim,100); self.energy_ready=False; self.banks=nn.ModuleList()
    def forward(self,x): return self.head(x)

def get_device(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if name=='auto' else name)

def extract(a,encoder,device):
    from torchvision import models, datasets
    from torch.utils.data import DataLoader
    path=Path(a.cache)/f'{encoder}.pt'; path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return
    if encoder=='resnet50':
        weights=models.ResNet50_Weights.IMAGENET1K_V2; model=models.resnet50(weights=weights); model.fc=nn.Identity()
    else:
        weights=models.ViT_B_16_Weights.IMAGENET1K_V1; model=models.vit_b_16(weights=weights); model.heads=nn.Identity()
    model.requires_grad_(False).eval().to(device); output={}
    with torch.inference_mode():
        for split in ('train','test'):
            ds=datasets.CIFAR100(a.data,train=split=='train',download=True,transform=weights.transforms())
            loader=DataLoader(ds,batch_size=a.extract_batch_size,num_workers=a.loader_workers,shuffle=False)
            xs=[]; ys=[]
            for i,(x,y) in enumerate(loader):
                xs.append(model(x.to(device)).float().cpu()); ys.append(y)
                if i%50==0: print(f'EXTRACT {encoder} {split} {i}/{len(loader)}',flush=True)
            output[split]=(torch.cat(xs),torch.cat(ys))
    output['weights']=str(weights); torch.save(output,path.with_suffix('.tmp')); path.with_suffix('.tmp').replace(path)

def stream_split(cache, seed, overlap):
    # Random class pairing; jitter individual arrival times, then sort once.
    # Every training example occurs exactly once in the external stream.
    rng=np.random.default_rng(seed)
    x,y=cache['train']; xt,yt=cache['test']; y=y.long(); yt=yt.long()
    classes=rng.permutation(100); groups=classes.reshape(50,2)
    ids=[]; times=[]; val=[]
    for g, pair in enumerate(groups):
        for c in pair:
            ix=rng.permutation(torch.where(y==int(c))[0].numpy())
            nv=max(1,round(.1*len(ix))); val.extend(ix[:nv]); tr=ix[nv:]
            ids.extend(tr); times.extend(g+rng.uniform(-.5-overlap,.5+overlap,len(tr)))
    order=np.asarray(ids)[np.argsort(times,kind='stable')]; vi=np.asarray(val)
    # Per-example normalization: no population statistics from future samples.
    def norm(t): return F.normalize(t.float(),dim=-1)*math.sqrt(t.shape[-1])
    return norm(x[order]),y[order],norm(x[vi]),y[vi],norm(xt),yt,order,vi,groups

class Replay:
    def __init__(self,capacity,seed):
        self.capacity=capacity; self.rng=np.random.default_rng(seed); self.x=[]; self.y=[]; self.seen=0
    def sample(self,n,device):
        if not self.x: return None
        ids=self.rng.choice(len(self.x),min(n,len(self.x)),replace=False)
        return torch.stack([self.x[i] for i in ids]).to(device),torch.stack([self.y[i] for i in ids]).to(device)
    def add(self,x,y):
        for u,v in zip(x.detach().cpu(),y.detach().cpu()):
            self.seen+=1
            j=len(self.x) if len(self.x)<self.capacity else int(self.rng.integers(self.seen))
            if j>=self.capacity: continue
            if j==len(self.x): self.x.append(u.clone()); self.y.append(v.clone())
            else: self.x[j]=u.clone(); self.y[j]=v.clone()

@torch.no_grad()
def class_accuracy(model,x,y,batch):
    model.eval(); counts=torch.zeros(100); correct=torch.zeros(100)
    for u,v in zip(x.split(batch),y.split(batch)):
        pred=model(u).argmax(-1); vc=v.cpu(); counts+=torch.bincount(vc,minlength=100); correct+=torch.bincount(vc,weights=(pred==v).float().cpu(),minlength=100)
    return (correct/counts.clamp_min(1)).numpy()

def run_stream(a,seed,mode,data,device,out):
    x,y,xv,yv,xt,yt,order,vi,groups=data
    torch.manual_seed(seed); energy=mode in ('fixed','hebbian')
    model=(LinearProbe(a) if mode=='linear' else Net(a,energy)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    # Match maximum allocated energy buffer bytes, including sigma and step cap.
    budget=4*a.width*(a.max_basis*(a.stem_dim+a.width+2)+4)
    capacity=budget//(4*a.input_dim+8)
    replay=Replay(capacity,seed+991) if mode=='replay' else None
    seen=np.zeros(100,dtype=np.int64); peak=np.zeros(100); rows=[]; perclass=[]; online=0; total=0; updates=0; train_s=0.; adapt_s=0.; started=time.perf_counter()
    xv,yv,xt,yt=[t.to(device) for t in (xv,yv,xt,yt)]
    for start in range(0,len(y),a.batch_size):
        end=min(start+a.batch_size,len(y)); u=x[start:end].to(device); v=y[start:end].to(device)
        if energy and not model.energy_ready and start>=a.warmup:
            model.eval(); sync(device); t=time.perf_counter(); model.update_banks(x[:start].to(device),initialize=True); sync(device); adapt_s+=time.perf_counter()-t
        model.eval()
        with torch.no_grad(): online+=int((model(u).argmax(-1)==v).sum())
        total+=len(v); seen+=np.bincount(v.cpu().numpy(),minlength=100)
        model.train(); sync(device); t=time.perf_counter()
        extra=replay.sample(a.batch_size,device) if replay else None
        bx,by=(torch.cat((u,extra[0])),torch.cat((v,extra[1]))) if extra else (u,v)
        opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(bx),by,label_smoothing=a.label_smoothing); loss.backward(); opt.step(); updates+=1
        if replay: replay.add(u,v)
        sync(device); train_s+=time.perf_counter()-t
        if mode=='hebbian' and model.energy_ready:
            model.eval(); sync(device); t=time.perf_counter(); model.update_banks(u); sync(device); adapt_s+=time.perf_counter()-t
        if updates%a.eval_every==0 or end==len(y):
            acc=class_accuracy(model,xv,yv,a.batch_size); mask=seen>0; old=peak.copy(); peak=np.maximum(peak,acc*mask)
            forgetting=float(np.maximum(old[mask]-acc[mask],0).mean())
            centers=sum(int((b.weights>0).sum()) for b in model.banks) if model.energy_ready else 0
            row=dict(observations=end,updates=updates,online_acc=online/total,val_all_acc=float(acc.mean()),val_seen_acc=float(acc[mask].mean()),forgetting=forgetting,seen_classes=int(mask.sum()),active_centers=centers,replay_items=len(replay.x) if replay else 0,train_seconds=train_s,adapt_seconds=adapt_s)
            rows.append(row); perclass.append(dict(observations=end,**{f'class_{i}':float(acc[i]) for i in range(100)})); write_csv(out/'history.csv',rows); write_csv(out/'class_accuracy.csv',perclass)
            print(f'{mode:8s} seed={seed} n={end:5d}/{len(y)} online={100*online/total:.2f}% seen={100*row["val_seen_acc"]:.2f}% all={100*row["val_all_acc"]:.2f}% forgetting={100*forgetting:.2f}pp centers={centers} time={train_s+adapt_s:.1f}s',flush=True)
    test=class_accuracy(model,xt,yt,a.batch_size); minima=[b.cpu().count_minima() for b in copy.deepcopy(model.banks)] if model.energy_ready else []
    torch.save(dict(state_dict=model.state_dict(),energy_ready=model.energy_ready),out/'final.pt')
    result=dict(seed=seed,mode=mode,**rows[-1],test_acc=float(test.mean()),detected_minima=sum(map(sum,minima)),energy_budget_bytes=budget,replay_capacity=capacity if replay else 0,replay_bytes=len(replay.x)*(4*a.input_dim+8) if replay else 0,model_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),wall_seconds=time.perf_counter()-started)
    (out/'metrics.tmp').write_text(json.dumps(result,indent=2)); (out/'metrics.tmp').replace(out/'metrics.json')

def main():
    p=argparse.ArgumentParser()
    for k,v in dict(stem_dim=128,width=64,batch_size=32,warmup=256,wells=4,max_basis=16,steps=8,hebb_passes=1,threads=1,eval_every=50,extract_batch_size=64,loader_workers=0).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(alpha=.25,lr=.0003,weight_decay=.01,dropout=.2,label_smoothing=.1,strength=1.,sigma_ratio=.10,coverage_factor=.20,step_size=.20,gamma=.3,hebb_eta=.001,rho=.95,novelty=2.,decay=.0001,max_weight=100.,initial_weight=.1,overlap=.25).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    p.add_argument('--models',default='linear,mlp,fixed,hebbian,replay'); p.add_argument('--seeds',default='0'); p.add_argument('--device',default='auto'); p.add_argument('--cache',default='data/cifar100_embeddings'); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/cifar100_taskfree_50'); p.add_argument('--stage',choices=['main','extract','summary'],default='main'); a=p.parse_args()
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); torch.set_num_threads(a.threads)
    if a.stage=='extract': extract(a,'resnet50',get_device(a.device)); return
    if a.stage=='main':
        if a.warmup<a.wells or a.warmup%a.batch_size or a.max_basis<a.wells or a.overlap<0 or a.eval_every<1: p.error('Invalid warm-up, bank size, overlap or evaluation interval')
        modes=a.models.split(','); assert set(modes)<= {'linear','mlp','fixed','hebbian','replay'}
        cache=torch.load(Path(a.cache)/'resnet50.pt',map_location='cpu',weights_only=True); a.input_dim=cache['train'][0].shape[1]; device=get_device(a.device)
        for seed in map(int,a.seeds.split(',')):
            data=stream_split(cache,seed,a.overlap); sd=root/f'seed_{seed}'; sd.mkdir(exist_ok=True)
            cfg={k:v for k,v in vars(a).items() if k not in ('models','seeds','stage','out')}; cp=sd/'config.json'
            if cp.exists() and json.loads(cp.read_text())!=cfg: raise SystemExit(f'Configuration mismatch: {sd}')
            cp.write_text(json.dumps(cfg,indent=2)); np.savez(sd/'stream.npz',order=data[6],validation=data[7],groups=data[8])
            for mode in modes:
                out=sd/mode; out.mkdir(exist_ok=True)
                if not (out/'metrics.json').exists(): run_stream(a,seed,mode,data,device,out)
    rows=[json.loads(p.read_text()) for p in sorted(root.glob('seed_*/*/metrics.json'))]
    if rows:
        write_csv(root/'summary.csv',rows)
        agg=[]
        for mode in sorted(set(r['mode'] for r in rows)):
            rs=[r for r in rows if r['mode']==mode]; row=dict(mode=mode,n=len(rs))
            for k in ('online_acc','val_seen_acc','test_acc','forgetting','train_seconds','adapt_seconds','wall_seconds','detected_minima'):
                v=[r[k] for r in rs]; row[k+'_mean']=float(np.mean(v)); row[k+'_std']=float(np.std(v,ddof=1)) if len(v)>1 else float('nan')
            agg.append(row)
        write_csv(root/'aggregate.csv',agg)

if __name__=='__main__': main()
