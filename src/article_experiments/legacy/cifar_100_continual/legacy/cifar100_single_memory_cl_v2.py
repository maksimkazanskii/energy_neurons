#!/usr/bin/env python3
"""Task-free CIFAR-100: shared single-neuron associative memory with matched MLP readout."""
import argparse, copy, csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Bank(nn.Module):
    """One shared multidimensional associative landscape, independent of labels."""
    def __init__(self,a):
        super().__init__(); self.a=a
        self.register_buffer('centers',torch.zeros(a.max_basis,a.input_dim))
        self.register_buffer('weights',torch.zeros(a.max_basis))
        self.register_buffer('sigma',torch.tensor(1.))
        self.register_buffer('threshold',torch.tensor(1.))
    def q(self,x):
        return (x.square().sum(-1,keepdim=True)+self.centers.square().sum(-1)-2*x@self.centers.T).clamp_min(0)/self.sigma.square()
    @torch.no_grad()
    def initialize(self,x):
        # Online-only scale proxy: nearest-neighbor distance among warm-up cues.
        d=torch.cdist(x.cpu(),x.cpu()); d.fill_diagonal_(float('inf'))
        noise=float(d.min(-1).values.median()); self.sigma.fill_(max(noise*self.a.sigma_ratio,1e-6))
        self.threshold.fill_(max(self.a.novelty*float(self.sigma),self.a.noise_factor*noise))
        for u in x: self.allocate(u)
    @torch.no_grad()
    def allocate(self,u):
        free=self.weights==0
        if not bool(free.any()): return
        q=self.q(u[None])[0].masked_fill(free,float('inf'))
        if float(q.min().sqrt()*self.sigma)>float(self.threshold):
            j=int(free.long().argmax()); self.centers[j]=u; self.weights[j]=self.a.initial_weight*self.sigma.square()
    def relax(self,u,autonomous=True):
        # Gaussian mean-shift / majorization-minimization of the same energy.
        # Each update minimizes a tangent quadratic upper bound on energy.
        # No global sum-of-weights step cap. Preserve cues in flat regions.
        z=u.clone(); a=self.a
        for gamma,limit in [(a.gamma,a.steps)]+([(0.,a.autonomous_steps)] if autonomous else []):
            for _ in range(limit):
                f=torch.exp(-.5*self.q(z))*self.weights/self.sigma.square()
                mass=f.sum(-1,keepdim=True)
                den=mass+a.kappa+gamma
                new=(f@self.centers+gamma*u)/den.clamp_min(1e-30)
                new=torch.where(den>1e-12,new,z)
                change=(new-z).norm(dim=-1)
                z=new
                if bool((change<=a.relax_tol*self.sigma).all()): break
        return z
    @torch.no_grad()
    def adapt(self,x):
        for u in x:
            self.allocate(u)
            z=self.relax(u[None],False)
            pre=torch.exp(-.5*self.q(u[None])[0]); post=torch.exp(-.5*self.q(z)[0]); active=self.weights>0
            self.weights.mul_(1-self.a.decay)
            self.weights.add_(self.a.hebb_eta*self.sigma.square()*pre*((1-self.a.rho)*post+self.a.rho*pre)*active)
            self.weights.clamp_(max=self.a.max_weight*self.sigma.square())
    @torch.no_grad()
    def count_minima(self):
        c=self.centers[self.weights>0].cpu().double(); w=self.weights[self.weights>0].cpu().double(); s=self.sigma.cpu().double(); k=self.a.kappa
        if not len(c): return [0]
        z=torch.cat([c,torch.zeros_like(c[:1])]) if k>0 else c.clone(); c2=c.square().sum(-1)
        for _ in range(300):
            q=(z.square().sum(-1,keepdim=True)+c2-2*z@c.T).clamp_min(0)/s.square(); f=w*torch.exp(-.5*q)
            den=f.sum(-1,keepdim=True)+k*s.square(); new=torch.where(den>1e-30,(f@c)/den.clamp_min(1e-30),z)
            if (new-z).norm(dim=-1).max()<1e-8: z=new; break
            z=new
        unique=[]
        for v in z:
            delta=v-c; f=w*torch.exp(-.5*delta.square().sum(-1)/s.square()); g=k*v+(f[:,None]*delta).sum(0)/s.square()
            if g.norm()>=1e-5 or any((v-r).norm()<=max(1e-5,float(s)*.01) for r in unique): continue
            A=f.sqrt()[:,None]*delta; eig=k+f.sum()/s.square()-torch.linalg.eigvalsh(A@A.T)[-1]/s.pow(4)
            if g.norm()<1e-5 and eig>1e-8 and all((v-r).norm()>max(1e-5,float(s)*.01) for r in unique): unique.append(v)
        return [len(unique)]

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

class MLP(nn.Module):
    def __init__(self,a,energy=False):
        super().__init__(); self.a=a; self.energy_ready=False
        self.first=nn.Linear(a.input_dim,a.width); self.head=nn.Linear(a.width,100)
        self.banks=nn.ModuleList([Bank(a)]) if energy else nn.ModuleList()
    def forward(self,x):
        if self.energy_ready:
            with torch.no_grad(): z=self.banks[0].relax(x)
            x=(1-self.a.alpha)*x+self.a.alpha*z
        return self.head(F.relu(self.first(x)))
    @torch.no_grad()
    def update_banks(self,x,initialize=False):
        if initialize: self.banks[0].initialize(x)
        else: self.banks[0].adapt(x)
        self.energy_ready=True
    @torch.no_grad()
    def diagnostics(self,x):
        b=self.banks[0]; z=b.relax(x); q=b.q(x).masked_fill(b.weights<=0,float('inf')); nearest=q.min(-1).values.sqrt()
        base=self.head(F.relu(self.first(x))); actual=self(x)
        return dict(coverage=float((nearest<=4).float().mean()),nearest_sigma=float(nearest.mean()),relative_displacement=float(((z-x).norm(dim=-1)/x.norm(dim=-1).clamp_min(1e-8)).mean()),relative_output_displacement=float((actual-base).norm()/base.norm().clamp_min(1e-8)), weight_max=float(b.weights.max()/b.sigma.square()), sigma=float(b.sigma))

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

@torch.no_grad()
def class_accuracy(model,x,y,batch):
    model.eval(); counts=torch.zeros(100); correct=torch.zeros(100)
    for u,v in zip(x.split(batch),y.split(batch)):
        pred=model(u).argmax(-1); vc=v.cpu(); counts+=torch.bincount(vc,minlength=100); correct+=torch.bincount(vc,weights=(pred==v).float().cpu(),minlength=100)
    return (correct/counts.clamp_min(1)).numpy()

def run_stream(a,seed,mode,data,device,out):
    x,y,xv,yv,xt,yt,order,vi,groups=data
    # Warm-up observations are used only once for gradient training;
    # the initial energy dictionary is constructed from those observed cues.
    torch.manual_seed(seed); energy=mode in ('fixed','hebbian')
    model=(LinearProbe(a) if mode=='linear' else MLP(a,energy)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    (out/'minima.jsonl').unlink(missing_ok=True)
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
        opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(u),v,label_smoothing=a.label_smoothing); loss.backward(); opt.step()
        updates+=1
        sync(device); train_s+=time.perf_counter()-t
        if mode=='hebbian' and model.energy_ready:
            model.eval(); sync(device); t=time.perf_counter(); model.update_banks(u); sync(device); adapt_s+=time.perf_counter()-t
        if updates%a.eval_every==0 or end==len(y):
            acc=class_accuracy(model,xv,yv,a.batch_size); mask=seen>0; old=peak.copy(); peak=np.maximum(peak,acc*mask)
            forgetting=float(np.maximum(old[mask]-acc[mask],0).mean())
            centers=sum(int((b.weights>0).sum()) for b in model.banks) if model.energy_ready else 0
            row=dict(observations=end,updates=updates,online_acc=online/total,val_all_acc=float(acc.mean()),val_seen_acc=float(acc[mask].mean()),forgetting=forgetting,seen_classes=int(mask.sum()),active_centers=centers,replay_items=0,train_seconds=train_s,adapt_seconds=adapt_s)
            if model.energy_ready: row.update(model.diagnostics(u))
            else: row.update(coverage=0.,nearest_sigma=0.,relative_displacement=0.,relative_output_displacement=0.,weight_max=0.,sigma=0.)
            row['detected_minima']=-1
            if a.minima_every and (len(rows)%a.minima_every==0 or end==len(y)):
                counts=model.banks[0].cpu().count_minima() if model.energy_ready else []
                if model.energy_ready: model.banks[0].to(device)
                row['detected_minima']=sum(counts)
                if counts:
                    with (out/'minima.jsonl').open('a') as f: f.write(json.dumps(dict(observations=end,counts=counts))+'\n')
            rows.append(row); perclass.append(dict(observations=end,**{f'class_{i}':float(acc[i]) for i in range(100)})); write_csv(out/'history.csv',rows); write_csv(out/'class_accuracy.csv',perclass)
            print(f'{mode:8s} seed={seed} n={end:5d}/{len(y)} online={100*online/total:.2f}% seen={100*row["val_seen_acc"]:.2f}% all={100*row["val_all_acc"]:.2f}% forgetting={100*forgetting:.2f}pp centers={centers} minima={row["detected_minima"]} time={train_s+adapt_s:.1f}s',flush=True)
    test=class_accuracy(model,xt,yt,a.batch_size); minima=[b.cpu().count_minima() for b in copy.deepcopy(model.banks)] if model.energy_ready else []
    torch.save(dict(state_dict=model.state_dict(),energy_ready=model.energy_ready),out/'final.pt')
    result=dict(seed=seed,mode=mode,**{k:v for k,v in rows[-1].items() if k != "detected_minima"},test_acc=float(test.mean()),detected_minima=sum(map(sum,minima)),replay_bytes=0,model_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),wall_seconds=time.perf_counter()-started)
    (out/'metrics.tmp').write_text(json.dumps(result,indent=2)); (out/'metrics.tmp').replace(out/'metrics.json')

def main():
    p=argparse.ArgumentParser()
    for k,v in dict(width=64,minima_every=5,autonomous_steps=16,batch_size=32,warmup=256,wells=4,max_basis=64,steps=8,hebb_passes=1,threads=1,eval_every=50,extract_batch_size=64,loader_workers=0).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(relax_tol=1e-4,memory_sigma=12.,memory_novelty=1.5,alpha=.5,lr=.001,weight_decay=0.,dropout=0.,label_smoothing=0.,strength=1.,sigma_ratio=.5,coverage_factor=.50,step_size=.20,gamma=1.2,hebb_eta=.035,kappa=0.,noise_factor=1.5,rho=.95,novelty=1.5,decay=0.,max_weight=10.,initial_weight=1.,overlap=.25).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    p.add_argument('--models',default='linear,mlp,fixed,hebbian'); p.add_argument('--seeds',default='0'); p.add_argument('--device',default='auto'); p.add_argument('--cache',default='data/cifar100_embeddings'); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/cifar100_single_memory_cl'); p.add_argument('--stage',choices=['main','extract','summary'],default='main'); a=p.parse_args()
    if not (0<=a.decay<1 and a.max_weight>=a.initial_weight>0 and a.kappa>=0 and a.gamma>0 and a.relax_tol>0 and a.sigma_ratio>0 and a.hebb_eta>=0): p.error("Invalid energy parameters")
    if a.memory_sigma<=0 or a.memory_novelty<=0 or a.steps<1 or a.autonomous_steps<1: p.error("Invalid memory settings")
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); torch.set_num_threads(a.threads)
    if a.stage=='extract': extract(a,'resnet50',get_device(a.device)); return
    if a.stage=='main':
        if a.warmup<a.wells or a.warmup%a.batch_size or a.max_basis<a.wells or a.overlap<0 or a.eval_every<1: p.error('Invalid warm-up, bank size, overlap or evaluation interval')
        modes=a.models.split(','); assert set(modes)<= {'linear','mlp','fixed','hebbian'}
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
