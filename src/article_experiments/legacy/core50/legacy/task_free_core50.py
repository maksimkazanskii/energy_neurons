#!/usr/bin/env python3
"""Sparse associative energy classifier, task-free CORe50-NI benchmark."""
import argparse, csv, json, time, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class AssociativeEnergyNeuron(nn.Module):
    def __init__(self, dim, a, mode):
        super().__init__(); self.a=a; self.mode=mode; self.dim=dim
        self.register_buffer('centers',torch.zeros(a.max_basis,dim))
        self.register_buffer('weights',torch.zeros(a.max_basis))
        self.register_buffer('associations',torch.zeros(a.max_basis,50))
        self.register_buffer('center_norms',torch.zeros(a.max_basis))
        self.adaptive=mode.startswith('adaptive'); self.register_buffer('owners',torch.full((a.max_basis,),-1,dtype=torch.long)); self.n_active=0; self.rejected=0; self.queries=0; self.local_sum=0; self.truncated=0; self.empty=0
    def neighborhood(self,x):
        n=self.n_active
        d=(x.square().sum(-1,keepdim=True)+self.center_norms[:n]-2*x@self.centers[:n].T).clamp_min(0)
        ds,ix=d.topk(min(n,self.a.max_active),largest=False,sorted=True)
        radius=(self.a.cutoff*self.a.sigma)**2
        return ix,ds,ds<=radius,(d<=radius).sum(-1)
    def logphi(self,z,c):
        return -(z[:,None,:]-c).square().sum(-1)/(2*self.a.sigma**2)
    def relax(self,u,c,w,valid):
        z=u; s2=self.a.sigma**2; gamma=self.a.gamma
        for _ in range(self.a.steps):
            f=self.logphi(z,c).exp()*w*valid/s2
            den=f.sum(-1,keepdim=True)+gamma
            z=(torch.bmm(f[:,None,:],c).squeeze(1)+gamma*u)/den.clamp_min(1e-30)
        return z
    @torch.no_grad()
    def forward(self,u):
        if not self.n_active: return u.new_zeros((len(u),50))
        ix,ds,valid,_=self.neighborhood(u); c=self.centers[ix]; w=self.weights[ix]
        z=u if self.mode in ('hebbian_no_relax','adaptive_no_relax','adaptive_centers') or self.a.alpha==0 else self.relax(u,c,w,valid)
        z=u+self.a.alpha*(z-u)
        assoc=self.associations[ix]; mass=assoc.sum(-1,keepdim=True); labeled=mass[...,0]>0
        mask=valid & labeled
        fallback=F.one_hot(ds.masked_fill(~labeled,float('inf')).argmin(-1),ix.shape[-1]).bool() & labeled
        mask=torch.where(mask.any(-1,keepdim=True),mask,fallback)
        logits=(self.logphi(z,c)+w.clamp_min(1e-30).log()).masked_fill(~mask,-torch.inf)
        logits=torch.where(mask.any(-1,keepdim=True),logits,torch.zeros_like(logits))
        return torch.bmm((logits.softmax(-1)*mask)[:,None,:],assoc/mass.clamp_min(1e-12)).squeeze(1)
    @torch.no_grad()
    def update(self,u,y,allow_allocation=True):
        x=u[None]; a=self.a
        if self.adaptive:
            self.update_adaptive(u,y)
            return
        if self.n_active:
            ix,ds,valid,count=self.neighborhood(x); ix,ds,valid=ix[0],ds[0],valid[0]; count=int(count[0]); novel=bool(ds[0]>(a.novelty*a.sigma)**2)
        else:
            ix=torch.empty(0,dtype=torch.long,device=u.device); ds=u.new_empty(0); valid=ix.bool(); count=0; novel=True
        if allow_allocation and novel:
            if self.n_active<a.max_basis:
                j=self.n_active; self.n_active+=1; self.centers[j]=u; self.center_norms[j]=u.square().sum(); self.weights[j]=a.initial_weight*a.sigma**2
                ix=torch.cat((ix.new_tensor([j]),ix))[:a.max_active]; ds=torch.cat((ds.new_zeros(1),ds))[:a.max_active]; valid=torch.cat((valid.new_ones(1),valid))[:a.max_active]; count+=1
            else: self.rejected+=1
        self.queries+=1; self.local_sum+=min(count,a.max_active); self.truncated+=int(count>a.max_active); self.empty+=int(count==0)
        local=ix[valid]
        if not len(local):
            if len(ix): self.associations[ix[0],y]+=a.association_eta
            return
        if self.mode in ('hebbian','hebbian_no_relax'):
            c=self.centers[local][None]; w=self.weights[local][None]; mask=torch.ones_like(w,dtype=torch.bool)
            z=self.relax(x,c,w,mask); pre=self.logphi(x,c).exp()[0]; post=self.logphi(z,c).exp()[0]
            self.weights[local]=(w[0]*(1-a.decay)+a.hebb_eta*a.sigma**2*pre*((1-a.rho)*post+a.rho*pre)).clamp(1e-12,a.max_weight*a.sigma**2)
        k=min(a.association_topk,len(local)); r=(-ds[valid][:k]/(2*a.sigma**2)).softmax(0)
        self.associations[local[:k],y]+=a.association_eta*r
    @torch.no_grad()
    def update_adaptive(self,u,y):
        a=self.a; n=self.n_active; x=u[None]
        d=(u.square().sum()+self.center_norms[:n]-2*self.centers[:n]@u).clamp_min(0)
        compatible=self.owners[:n]==y
        j=int(d.masked_fill(~compatible,float('inf')).argmin()) if bool(compatible.any()) else -1
        novel=j<0 or bool(d[j]>(a.novelty*a.sigma)**2)
        if novel and n<a.max_basis:
            j=n; self.n_active+=1; self.centers[j]=u; self.center_norms[j]=u.square().sum()
            self.weights[j]=a.initial_weight*a.sigma**2; self.owners[j]=y
            self.associations[j,y]=1
        elif j>=0:
            if novel: self.rejected+=1
            self.centers[j]=F.normalize(self.centers[j]+a.center_eta*(u-self.centers[j]),dim=0)
            self.center_norms[j]=self.centers[j].square().sum()
        else:
            self.rejected+=1
        ix,ds,valid,count=self.neighborhood(x); local=ix[0,valid[0]]
        count=int(count[0]); self.queries+=1; self.local_sum+=min(count,a.max_active); self.truncated+=int(count>a.max_active); self.empty+=int(count==0)
        if self.mode!='adaptive_centers' and len(local):
            c=self.centers[local][None]; w=self.weights[local][None]; mask=torch.ones_like(w,dtype=torch.bool)
            z=self.relax(x,c,w,mask); pre=self.logphi(x,c).exp()[0]; post=self.logphi(z,c).exp()[0]
            self.weights[local]=(w[0]*(1-a.decay)+a.hebb_eta*a.sigma**2*pre*((1-a.rho)*post+a.rho*pre)).clamp(1e-12,a.max_weight*a.sigma**2)
    def diagnostics(self):
        n=self.n_active; q=max(self.queries,1); b=(self.dim+102)*4+8; assoc=self.associations[:n]
        return dict(centers=n,memory_bytes=n*b,allocated_bytes=self.a.max_basis*b,mean_weight=float(self.weights[:n].mean()) if n else 0.,association_purity=float((assoc.max(-1).values/assoc.sum(-1).clamp_min(1e-12)).mean()) if n else 0.,rejected_allocations=self.rejected,mean_local_components=self.local_sum/q,truncated_fraction=self.truncated/q,empty_neighborhood_fraction=self.empty/q)

class NCM(nn.Module):
    def __init__(self,d):
        super().__init__(); self.register_buffer('sums',torch.zeros(50,d)); self.register_buffer('counts',torch.zeros(50))
    def forward(self,x): return (x@F.normalize(self.sums,dim=-1).T).masked_fill(self.counts[None]==0,-1e9)
    @torch.no_grad()
    def update(self,x,y):
        self.sums.index_add_(0,y,x); self.counts.index_add_(0,y,torch.ones_like(y,dtype=x.dtype))

class EMANCM(NCM):
    def __init__(self,d,eta): super().__init__(d); self.eta=eta
    @torch.no_grad()
    def update(self,x,y):
        for u,c in zip(x,y.tolist()):
            if self.counts[c]==0: self.sums[c]=u
            else: self.sums[c].lerp_(u,self.eta)
            self.counts[c]+=1

class MultiNCM(nn.Module):
    def __init__(self,d,a):
        super().__init__(); self.a=a; self.k=max(1,a.max_basis//50)
        self.register_buffer('centers',torch.zeros(50,self.k,d)); self.register_buffer('counts',torch.zeros(50,self.k))
    def forward(self,x):
        scores=(x@F.normalize(self.centers,dim=-1).flatten(0,1).T).reshape(len(x),50,self.k)
        return scores.masked_fill(self.counts[None]==0,-1e9).amax(-1)
    @torch.no_grad()
    def update(self,x,y):
        for u,c in zip(x,y.tolist()):
            active=self.counts[c]>0; n=int(active.sum()); scores=F.normalize(self.centers[c],dim=-1)@u
            j=int(scores.masked_fill(~active,-1e9).argmax())
            if n<self.k and (n==0 or 2-2*float(scores[j])>(self.a.novelty*self.a.sigma)**2): j=n; self.centers[c,j]=u
            else: self.centers[c,j]=F.normalize(self.centers[c,j].lerp(u,self.a.center_eta),dim=0)
            self.counts[c,j]+=1

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)
    elif device.type=='mps': torch.mps.synchronize()

def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def get_device(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if name=='auto' else name)

def extract(a,encoder,device):
    from torchvision import models
    from torch.utils.data import DataLoader, Dataset
    from PIL import Image
    path=Path(a.cache); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        cached=torch.load(path,map_location='cpu',weights_only=True)
        if cached.get('encoder')!=encoder or cached.get('frame_stride')!=a.frame_stride: raise ValueError('Cache encoder/stride mismatch; choose a new cache path')
        return
    if encoder=='resnet50':
        weights=models.ResNet50_Weights.IMAGENET1K_V2; model=models.resnet50(weights=weights); model.fc=nn.Identity()
    else:
        weights=models.ViT_B_16_Weights.IMAGENET1K_V1; model=models.vit_b_16(weights=weights); model.heads=nn.Identity()
    model.requires_grad_(False).eval().to(device)
    root=Path(a.data)
    if (root/'core50_128x128').is_dir(): root=root/'core50_128x128'
    class Frames(Dataset):
        def __init__(self,items): self.items=items; self.transform=weights.transforms()
        def __len__(self): return len(self.items)
        def __getitem__(self,i):
            p,y=self.items[i]
            with Image.open(p) as im: x=self.transform(im.convert('RGB'))
            return x,y
    output={'weights':str(weights),'encoder':encoder,'frame_stride':a.frame_stride,'sessions':{}}
    with torch.inference_mode():
        for session in range(1,12):
            items=[]
            for obj in range(1,51):
                folder=root/f's{session}'/f'o{obj}'
                frames=sorted(p for p in folder.glob('*') if p.suffix.lower() in ('.png','.jpg','.jpeg'))
                if not frames: raise FileNotFoundError(f'No frames in {folder}; extract CORe50 128x128 archive first')
                items.extend((p,obj-1) for p in frames[::a.frame_stride])
            loader=DataLoader(Frames(items),batch_size=a.extract_batch_size,num_workers=0,shuffle=False)
            xs=[]; ys=[]
            for x,y in loader: xs.append(model(x.to(device)).float().cpu()); ys.append(y)
            output['sessions'][session]=(torch.cat(xs),torch.cat(ys))
            print(f'EXTRACT session={session} n={len(items)}',flush=True)
    torch.save(output,path.with_suffix('.tmp')); path.with_suffix('.tmp').replace(path)

TRAIN_SESSIONS=(1,2,4,5,6,8,9,11)
TEST_SESSIONS=(3,7,10)

def stream_split(cache,seed,overlap):
    rng=np.random.default_rng(seed); xs=[]; ys=[]; times=[]; domains=[]; vx=[]; vy=[]; vd=[]
    for g,session in enumerate(TRAIN_SESSIONS):
        x,y=cache['sessions'][session]; tr=[]; val=[]
        for c in range(50):
            ix=torch.where(y==c)[0].numpy(); nv=max(1,round(.1*len(ix)))
            # Hold out a contiguous block of frames, not random adjacent video frames.
            if len(ix)<2: raise ValueError('Need at least two frames per object/session')
            start=int(rng.integers(0,len(ix)-nv+1)); val.extend(ix[start:start+nv]); tr.extend(np.concatenate((ix[:start],ix[start+nv:])))
        xs.append(x[tr]); ys.append(y[tr]); domains.extend([session]*len(tr)); times.extend(g+rng.uniform(-.5-overlap,.5+overlap,len(tr)))
        vx.append(x[val]); vy.append(y[val]); vd.extend([session]*len(val))
    order=np.argsort(times,kind='stable'); norm=lambda t:F.normalize(t.float(),dim=-1)
    xt=torch.cat([cache['sessions'][s][0] for s in TEST_SESSIONS]); yt=torch.cat([cache['sessions'][s][1] for s in TEST_SESSIONS])
    return norm(torch.cat(xs)[order]),torch.cat(ys)[order],norm(torch.cat(vx)),torch.cat(vy),norm(xt),yt,order,np.asarray(vd),np.asarray(domains)[order]

@torch.no_grad()
def class_accuracy(model,x,y,batch):
    model.eval(); counts=torch.zeros(50); correct=torch.zeros(50)
    for u,v in zip(x.split(batch),y.split(batch)):
        pred=model(u).argmax(-1); vc=v.cpu(); counts+=torch.bincount(vc,minlength=50); correct+=torch.bincount(vc,weights=(pred==v).float().cpu(),minlength=50)
    return (correct/counts.clamp_min(1)).numpy()

def run_stream(a,seed,mode,data,device,out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    x,y,xv,yv,xt,yt,*_=data; d=x.shape[1]
    energy=mode in ('fixed','allocation','hebbian','hebbian_no_relax','adaptive_centers','adaptive_no_relax','adaptive')
    model=(AssociativeEnergyNeuron(d,a,mode) if energy else NCM(d) if mode=='ncm' else EMANCM(d,a.center_eta) if mode=='ema_ncm' else MultiNCM(d,a) if mode=='multi_ncm' else nn.Linear(d,50) if mode=='linear' else nn.Sequential(nn.Linear(d,a.width),nn.ReLU(),nn.Linear(a.width,50))).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay) if mode in ('linear','mlp') else None
    xv,yv,xt,yt=[t.to(device) for t in (xv,yv,xt,yt)]
    seen=np.zeros(50,dtype=int); peak=np.zeros(50); rows=[]; perclass=[]; online=0; elapsed=0.; started=time.perf_counter()
    for start in range(0,len(y),a.batch_size):
        end=min(start+a.batch_size,len(y)); u=x[start:end].to(device); v=y[start:end].to(device)
        model.eval()
        with torch.no_grad(): online+=int((model(u).argmax(-1)==v).sum())
        seen+=np.bincount(y[start:end].numpy(),minlength=50); sync(device); t=time.perf_counter()
        if opt is not None:
            model.train(); opt.zero_grad(set_to_none=True); F.cross_entropy(model(u),v).backward(); opt.step()
        elif energy:
            for i,(sample,label) in enumerate(zip(u,y[start:end].tolist())): model.update(sample,label,mode!='fixed' or start+i<a.warmup)
        else: model.update(u,v)
        sync(device); elapsed+=time.perf_counter()-t
        if (start//a.batch_size+1)%a.eval_every and end!=len(y): continue
        acc=class_accuracy(model,xv,yv,a.eval_batch_size); mask=seen>0; forgetting=float(np.maximum(peak[mask]-acc[mask],0).mean()); peak[mask]=np.maximum(peak[mask],acc[mask])
        row=dict(seed=seed,model=mode,examples=end,seen_classes=int(mask.sum()),online_accuracy=online/end,seen_accuracy=float(acc[mask].mean()),all_accuracy=float(acc.mean()),forgetting=forgetting,update_seconds=elapsed,elapsed_seconds=time.perf_counter()-started)
        size=sum(t.numel()*t.element_size() for t in model.state_dict().values())
        row.update(model.diagnostics() if energy else dict(centers=0,memory_bytes=size,allocated_bytes=size,mean_weight=0.,association_purity=0.,rejected_allocations=0,mean_local_components=0.,truncated_fraction=0.,empty_neighborhood_fraction=0.))
        for session in TRAIN_SESSIONS:
            dm=torch.as_tensor(data[7]==session,device=device)
            row[f'val_session_{session}']=float(class_accuracy(model,xv[dm],yv[dm],a.eval_batch_size).mean())
        rows.append(row)
        perclass.extend(dict(seed=seed,model=mode,examples=end,**{'class':c},seen=int(seen[c]),accuracy=float(acc[c]),peak_accuracy=float(peak[c])) for c in range(50))
        write_csv(out/'history.csv',rows); write_csv(out/'per_class.csv',perclass)
        print(f'{mode:18s} seed={seed} n={end}/{len(y)} online={100*online/end:.2f}% seen={100*row["seen_accuracy"]:.2f}% forget={100*forgetting:.2f}pp centers={row["centers"]} local={row["mean_local_components"]:.1f} truncated={100*row["truncated_fraction"]:.1f}% empty={100*row["empty_neighborhood_fraction"]:.1f}% time={elapsed:.1f}s',flush=True)
    result=dict(rows[-1],test_accuracy=float(class_accuracy(model,xt,yt,a.eval_batch_size).mean()),clean_test_accuracy=float(class_accuracy(model,data[9].to(device),yt,a.eval_batch_size).mean()))
    torch.save(dict(state_dict=model.state_dict(),n_active=getattr(model,'n_active',0),args=vars(a),mode=mode,seed=seed),out/'model.pt'); write_csv(out/'summary.csv',[result]); print('FINAL',result,flush=True); return result

def corrupt(x,seed,noise,mask):
    # Independent per-example corruption in embedding space, shared by all models.
    g=torch.Generator().manual_seed(seed); chunks=[]
    for u in x.split(512):
        keep=torch.rand(u.shape,generator=g)>=mask
        v=u*keep+noise/np.sqrt(u.shape[1])*torch.randn(u.shape,generator=g)
        chunks.append(F.normalize(v,dim=-1))
    return torch.cat(chunks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k,v in dict(width=64,batch_size=32,warmup=256,max_basis=1024,max_active=32,steps=8,threads=4,eval_every=50,eval_batch_size=128,extract_batch_size=128,loader_workers=0,association_topk=3).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(sigma=.15,novelty=2.,cutoff=4.,alpha=1.,lr=.001,weight_decay=.0001,gamma=1.2,hebb_eta=.035,rho=.95,decay=0.,max_weight=100.,initial_weight=1.,overlap=.25,association_eta=1.,center_eta=.05,noise=0.,mask_fraction=0.).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    modes=['linear','mlp','ncm','ema_ncm','multi_ncm','fixed','allocation','hebbian','hebbian_no_relax','adaptive_centers','adaptive_no_relax','adaptive']; p.add_argument('--models',nargs='+',choices=modes,default=modes); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--device',default='auto'); p.add_argument('--cache',default='cache/core50_resnet50_v2.pt'); p.add_argument('--data',default='data/core50_128x128'); p.add_argument('--out',default='results/core50_ni/pilot'); p.add_argument('--encoder',choices=['resnet50','vit_b_16'],default='resnet50'); p.add_argument('--frame-stride',type=int,default=1); a=p.parse_args()
    if a.frame_stride<1 or a.max_basis<50: p.error('frame stride must be positive and max basis at least 50')
    if min(a.max_basis,a.max_active,a.steps,a.batch_size,a.eval_every,a.eval_batch_size,a.association_topk,a.warmup,a.threads)<1 or min(a.sigma,a.novelty,a.cutoff,a.gamma,a.initial_weight,a.association_eta)<=0 or not (0<=a.decay<1 and 0<=a.alpha<=1 and 0<=a.rho<=1 and a.max_weight>=a.initial_weight and a.hebb_eta>=0 and a.overlap>=0): p.error('Invalid parameters')
    if not (0<a.center_eta<=1 and a.noise>=0 and 0<=a.mask_fraction<1): p.error('Invalid corruption or center rate')
    torch.set_num_threads(a.threads); device=get_device(a.device); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(a).items() if k not in ('models','seeds')}; cp=root/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: p.error('Output directory has a different configuration; choose another --out')
    cp.write_text(json.dumps(cfg,indent=2)); print('Device:',device,flush=True)
    extract(a,a.encoder,device); cache=torch.load(a.cache,map_location='cpu',weights_only=True)
    for seed in a.seeds:
        data=stream_split(cache,seed,a.overlap); x,y,xv,yv,xt,yt,*meta=data; data=(corrupt(x,seed+10000,a.noise,a.mask_fraction),y,corrupt(xv,seed+20000,a.noise,a.mask_fraction),yv,corrupt(xt,seed+30000,a.noise,a.mask_fraction),yt,*meta,xt); sd=root/f'seed_{seed}'; sd.mkdir(exist_ok=True); np.savez(sd/'stream.npz',order=data[6],validation_sessions=data[7],stream_sessions=data[8])
        for mode in a.models:
            out=sd/mode; out.mkdir(exist_ok=True)
            run_stream(a,seed,mode,data,device,out)
            rows=[]
            for path in sorted(root.glob('seed_*/*/summary.csv')):
                with path.open() as f: rows.extend(csv.DictReader(f))
            write_csv(root/'summary.csv',rows)
if __name__=='__main__': main()
