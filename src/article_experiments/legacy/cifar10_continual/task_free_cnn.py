import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self,k,a,mode):
        super().__init__(); self.mode=mode; self.a=a
        self.encoder=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(128,64))
        self.head=nn.Linear(64,k)
        if self.energy:
            self.register_buffer('centers',torch.zeros(a.capacity,64)); self.register_buffer('weights',torch.zeros(a.capacity)); self.register_buffer('counts',torch.zeros(a.capacity)); self.n=0
    @property
    def energy(self): return self.mode in ('fixed','hebbian','adaptive','adaptive_no_relax')
    def encode(self,x): return F.normalize(self.encoder(x),dim=-1)
    def relax(self,u):
        if not self.energy or not self.n or self.mode=='adaptive_no_relax': return u
        c=self.centers[:self.n]; w=self.weights[:self.n]; z=u
        for _ in range(self.a.steps):
            d=(z.square().sum(-1,keepdim=True)+c.square().sum(-1)-2*z@c.T).clamp_min(0)
            f=torch.exp(-d/(2*self.a.sigma**2))*w/self.a.sigma**2
            z=(f@c+self.a.gamma*u)/(f.sum(-1,keepdim=True)+self.a.gamma)
        return z
    def forward(self,x):
        u=self.encode(x); return self.head((1-self.a.alpha)*u+self.a.alpha*self.relax(u))
    @torch.no_grad()
    def diagnostics(self,x):
        if not self.energy or not self.n:
            return dict(well_strength=self.a.well_strength,mean_weight=0.,max_weight_observed=0.,nearest_distance=0.,nearest_activation=0.,relax_displacement=0.,effective_displacement=0.)
        u=self.encode(x); z=self.relax(u); c=self.centers[:self.n]; w=self.weights[:self.n]
        d=(u.square().sum(-1,keepdim=True)+c.square().sum(-1)-2*u@c.T).clamp_min(0).min(-1).values
        displacement=float((z-u).norm(dim=-1).mean())
        return dict(well_strength=self.a.well_strength,mean_weight=float(w.mean()),max_weight_observed=float(w.max()),nearest_distance=float(d.sqrt().mean()),nearest_activation=float(torch.exp(-d/(2*self.a.sigma**2)).mean()),relax_displacement=displacement,effective_displacement=self.a.alpha*displacement)
    @torch.no_grad()
    def plasticity(self,u):
        if not self.energy: return
        a=self.a
        for v in u:
            if self.n<a.initial:
                self.centers[self.n].copy_(v); self.weights[self.n]=a.well_strength*a.sigma**2; self.counts[self.n]=1; self.n+=1; continue
            if self.mode=='fixed': continue
            c=self.centers[:self.n]; d=(c-v).square().sum(-1); j=int(d.argmin()); novel=float(d[j])>(a.novelty*a.sigma)**2
            if self.mode.startswith('adaptive') and novel and self.n<a.capacity:
                j=self.n; self.n+=1; self.centers[j].copy_(v); self.weights[j]=a.well_strength*a.sigma**2; self.counts[j]=1; continue
            z=self.relax(v[None])[0]; pre=torch.exp(-d/(2*a.sigma**2)); post=torch.exp(-(c-z).square().sum(-1)/(2*a.sigma**2))
            self.weights[:self.n].add_(a.hebb_eta*a.sigma**2*pre*(.95*pre+.05*post)).clamp_(max=a.max_weight*a.sigma**2)
            self.counts[j]+=1
            if self.mode.startswith('adaptive'):
                self.centers[j].copy_(F.normalize((1-a.center_eta)*c[j]+a.center_eta*v,dim=0))

class Replay:
    def __init__(self,capacity,seed): self.capacity=capacity; self.rng=random.Random(seed); self.items=[]; self.total=0
    def add(self,x,y):
        for v,t in zip(x,y):
            self.total+=1; item=(v.clone(),int(t))
            if len(self.items)<self.capacity: self.items.append(item)
            else:
                j=self.rng.randrange(self.total)
                if j<self.capacity: self.items[j]=item
    def sample(self,n):
        if not self.items: return None
        items=self.rng.sample(self.items,min(n,len(self.items))); return torch.stack([x for x,y in items]),torch.tensor([y for x,y in items])

def prep(x,device): return x.to(device).float().permute(0,3,1,2)/127.5-1

def split(y,seed,overlap):
    rng=np.random.default_rng(seed); classes=rng.permutation(np.unique(y)); train=[]; val=[]; times=[]
    for i,c in enumerate(classes):
        ids=rng.permutation(np.flatnonzero(y==c)); n=max(1,len(ids)//10); val.extend(ids[:n]); train.extend(ids[n:]); times.extend(i//2+rng.uniform(-.5-overlap,.5+overlap,len(ids)-n))
    return np.asarray(train)[np.argsort(times,kind='stable')],np.asarray(val)

@torch.no_grad()
def evaluate(model,x,y,device,k):
    model.eval(); good=torch.zeros(k); count=torch.zeros(k)
    for xx,yy in zip(x.split(256),y.split(256)):
        p=model(prep(xx,device)).argmax(1).cpu(); good+=torch.bincount(yy[p==yy],minlength=k); count+=torch.bincount(yy,minlength=k)
    return good/count.clamp_min(1)

def run(a,mode,seed,x,y,xv,yv,xt,yt,k,device,out):
    torch.manual_seed(seed); model=Model(k,a,mode).to(device); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    # Match replay storage to the full adaptive bank (float32 centers, weights, counts).
    bank_bytes=a.capacity*(64+2)*4; replay=Replay(bank_bytes//(3072+8),seed) if mode=='replay' else None
    seen=torch.zeros(k,dtype=torch.bool); best=torch.zeros(k); correct=0; total=0; rows=[]; start=time.time()
    for b,(xx,yy) in enumerate(zip(x.split(a.batch),y.split(a.batch))):
        model.eval(); u=prep(xx,device); target=yy.to(device)
        with torch.no_grad(): correct+=int((model(u).argmax(1)==target).sum())
        total+=len(yy); model.train(); sample=replay.sample(a.batch) if replay else None
        if sample is not None:
            rx,ry=sample; inp=torch.cat([u,prep(rx,device)]); labels=torch.cat([target,ry.to(device)])
        else: inp,labels=u,target
        opt.zero_grad(); loss=F.cross_entropy(model(inp),labels); loss.backward(); opt.step()
        if model.energy:
            with torch.no_grad(): model.plasticity(model.encode(u))
        if replay is not None: replay.add(xx,yy)
        seen[yy.unique()]=True
        if (b+1)%a.eval_every==0 or total==len(y):
            acc=evaluate(model,xv,yv,device,k); best[seen]=torch.maximum(best[seen],acc[seen]); row=dict(seed=seed,model=mode,examples=total,online_accuracy=correct/total,seen_accuracy=float(acc[seen].mean()),all_accuracy=float(acc.mean()),forgetting=float((best[seen]-acc[seen]).mean()),centers=getattr(model,'n',0),memory_bytes=sum(p.numel()*p.element_size() for p in model.parameters())+(bank_bytes if model.energy else 0)+(len(replay.items)*3080 if replay else 0),seconds=time.time()-start); row.update(model.diagnostics(u)); rows.append(row); print(row,flush=True)
    result=dict(rows[-1],test_accuracy=float(evaluate(model,xt,yt,device,k).mean())); out.mkdir(parents=True,exist_ok=True)
    for name,rr in [('history.csv',rows),('summary.csv',[result])]:
        with (out/name).open('w') as f: w=csv.DictWriter(f,fieldnames=rr[0].keys()); w.writeheader(); w.writerows(rr)
    torch.save(dict(state=model.state_dict(),n=getattr(model,'n',0),args=vars(a)),out/'model.pt'); print('FINAL',result,flush=True)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['cifar10','cifar100'],default='cifar10'); p.add_argument('--models',nargs='+',choices=['cnn','replay','fixed','hebbian','adaptive','adaptive_no_relax'],default=['cnn','replay','fixed','hebbian','adaptive']); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--device',default='auto'); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/cifar10_continual/cnn_pilot'); p.add_argument('--smoke',action='store_true')
    for k,v in dict(batch=32,capacity=1024,initial=64,steps=4,eval_every=50,threads=4).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lr=.001,sigma=.25,novelty=2.,gamma=1.2,alpha=.5,hebb_eta=.035,center_eta=.05,overlap=.25,well_strength=1.,max_weight=100.).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    a=p.parse_args(); assert 0<a.initial<=a.capacity and a.sigma>0 and a.gamma>0 and a.batch>0 and a.eval_every>0
    assert 0<a.well_strength<=a.max_weight
    torch.set_num_threads(a.threads); device=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device); k=10 if a.dataset=='cifar10' else 100
    if a.smoke:
        g=torch.Generator().manual_seed(1); y=torch.arange(k).repeat_interleave(12); x=torch.randint(0,256,(len(y),32,32,3),dtype=torch.uint8,generator=g); xt=x.clone(); yt=y.clone()
    else:
        from torchvision.datasets import CIFAR10,CIFAR100
        cls=CIFAR10 if k==10 else CIFAR100; tr=cls(a.data,train=True,download=True); te=cls(a.data,train=False,download=True); x=torch.from_numpy(tr.data); y=torch.tensor(tr.targets); xt=torch.from_numpy(te.data); yt=torch.tensor(te.targets)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); cfg={key:v for key,v in vars(a).items() if key not in ('models','seeds')}; cp=root/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: p.error('Choose a new output directory for changed configuration')
    cp.write_text(json.dumps(cfg,indent=2)); print('Device:',device,flush=True)
    for seed in a.seeds:
        tr,va=split(y.numpy(),seed,a.overlap)
        for mode in a.models: run(a,mode,seed,x[tr],y[tr],x[va],y[va],xt,yt,k,device,root/f'seed_{seed}'/mode)
    rows=[]
    for f in sorted(root.glob('seed_*/*/summary.csv')):
        with f.open() as h: rows.extend(csv.DictReader(h))
    with (root/'summary.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
