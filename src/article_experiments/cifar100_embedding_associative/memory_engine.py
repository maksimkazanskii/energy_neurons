"""Task-free, label-free associative memory benchmark. Python 3.10+, torch, torchvision, numpy."""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def embeddings(a):
    if a.dim != 768:
        raise ValueError("CIFAR-100 uses raw 16x16 RGB (768 dimensions)")
    cache=Path(a.cache or 'cache/cifar100_raw_16x16_rgb.pt')
    if cache.exists():
        x=torch.load(cache,map_location='cpu',weights_only=True).float()
    else:
        from torchvision import datasets, transforms
        transform=transforms.Compose([transforms.Resize((16,16),antialias=True),transforms.ToTensor()])
        ds=datasets.CIFAR100(a.data,train=True,download=True,transform=transform)
        chunks=[]
        for batch,_ in torch.utils.data.DataLoader(ds,batch_size=a.extract_batch,num_workers=0):
            # Spatially contiguous RGB values, no encoder or label information.
            chunks.append(batch.permute(0,2,3,1).reshape(len(batch),-1))
        x=torch.cat(chunks)
        cache.parent.mkdir(parents=True,exist_ok=True)
        torch.save(x,cache)
    if x.shape != (50000,768) or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError("Invalid CIFAR-100 training pixel cache")
    return x

def corrupt(x,noise,mask,g):
    keep=torch.rand(x.shape,generator=g)>=mask
    return (x+noise*torch.randn(x.shape,generator=g))*keep,keep

VARIANTS = ('energy_m', 'energy_n', 'energy_mn', 'energy_mnc', 'energy_mn_nohebb')

class Bank:
    def __init__(self,a,d,kind,seed):
        self.a=a; self.kind=kind; self.d=d; self.rng=np.random.default_rng(seed); self.n=0
        self.m=a.units if kind in ('energy','allocation','fixed','one_step','local_rbf','local_hopfield',*VARIANTS) else 1
        self.k=d//self.m; self.cap=(a.budget-8*self.m-a.coupling_bytes)//(4*self.m*(self.k+1)); self.cap=max(1,self.cap)
        self.c=torch.zeros(self.m,self.cap,self.k,device=a.device); self.w=torch.zeros(self.m,self.cap,device=a.device); self.count=torch.zeros(self.m,dtype=torch.long,device=a.device)
        if kind == 'energy_mnc':
            self.cross = torch.zeros(d,d,device=a.device)
            self.mean = torch.zeros(d,device=a.device)
    def distances(self,x,keep=None):
        # x: batch, units, dimensions; output batch, units, slots
        if keep is None: return (x.square().sum(-1,keepdim=True)+self.c.square().sum(-1)[None]-2*torch.einsum('bmd,mkd->bmk',x,self.c)).clamp_min(0)
        return ( (x.square()*keep).sum(-1,keepdim=True)+torch.einsum('bmd,mkd->bmk',keep.float(),self.c.square())-2*torch.einsum('bmd,mkd->bmk',x*keep,self.c)).clamp_min(0)*self.k/keep.sum(-1,keepdim=True).clamp_min(1)
    def valid(self): return torch.arange(self.cap,device=self.c.device)[None,:]<self.count[:,None]
    @torch.no_grad()
    def update(self,x):
        x=x.reshape(-1,self.m,self.k); self.n+=1
        if self.kind == 'local_hopfield':
            # Independent uniform reservoirs, one per local block.
            for i in range(self.m):
                j = self.n-1 if self.n<=self.cap else int(self.rng.integers(self.n))
                if j<self.cap:
                    self.c[i,j]=x[0,i]; self.w[i,j]=1
                    self.count[i]=min(self.n,self.cap)
            return
        if self.kind in ('knn','hopfield','hopfield_iter'):
            j=self.n-1 if self.n<=self.cap else int(self.rng.integers(self.n))
            if j<self.cap: self.c[0,j]=x[0,0]; self.w[0,j]=1; self.count[0]=min(self.n,self.cap)
            return
        dist=self.distances(x)[0].masked_fill(~self.valid(),float('inf')); nearest,idx=dist.min(-1)
        for i in range(self.m):
            n=int(self.count[i]); j=int(idx[i]); new=n==0 or ((self.kind!='fixed' or self.n<=self.a.warmup) and nearest[i]>self.a.novelty**2*self.a.sigma**2*self.k)
            if new and n<self.cap:
                self.c[i,n]=x[0,i]; self.w[i,n]=1; self.count[i]+=1
            elif self.kind in ('rbf','local_rbf') and n:
                self.c[i,j].lerp_(x[0,i],self.a.center_eta)
        if self.kind in ('energy','one_step',*VARIANTS) and self.kind != 'energy_mn_nohebb':
            phi=torch.exp(-self.distances(x)[0]/(2*self.a.sigma**2*self.k))*self.valid()
            z=self.retrieve(x.reshape(1,-1),torch.ones_like(x.reshape(1,-1),dtype=torch.bool),learning=True).reshape(1,self.m,self.k)
            post=torch.exp(-self.distances(z)[0]/(2*self.a.sigma**2*self.k))*self.valid()
            self.w.add_(self.a.eta*phi*(self.a.rho*phi+(1-self.a.rho)*post)).clamp_(max=10)
        if self.kind == 'energy_mnc':
            v=x.flatten(); delta=v-self.mean; self.mean.add_(delta/self.n)
            self.cross.add_(torch.outer(delta,v-self.mean))
    @torch.no_grad()
    def retrieve(self,q,keep,learning=False):
        x=q.reshape(-1,self.m,self.k); mask=keep.reshape_as(x); valid=self.valid(); z=x.clone()
        if self.kind=='knn':
            dist=self.distances(x,mask).masked_fill(~valid,float('inf'))
            v,idx=dist.topk(min(self.a.neighbors,int(self.count[0])),largest=False)
            weights=(-v/(2*self.a.sigma**2*self.k)).softmax(-1)
            return (self.c[0,idx[:,0]]*weights[:,0,:,None]).sum(1)
        if self.kind in ('hopfield_iter','local_hopfield'):
            # Modern Hopfield dot-product update with soft observed-coordinate fidelity.
            # Missing coordinates are initialized to zero; observed values use soft fidelity.
            for _ in range(self.a.steps):
                logits=torch.einsum('bmd,mkd->bmk',z,self.c)/(self.a.sigma**2*self.k)
                p=logits.masked_fill(~valid,-1e9).softmax(-1)*valid
                z=torch.einsum('bmk,mkd->bmd',p,self.c)
                # Soft fidelity, rather than hard clamping, also permits denoising.
                z=torch.where(mask,(z+self.a.gamma*x)/(1+self.a.gamma),z)
            return z.reshape_as(q)
        if self.kind in ('rbf','local_rbf','hopfield'):
            p=(-self.distances(x,mask)/(2*self.a.sigma**2*self.k)).masked_fill(~valid,-1e9).softmax(-1)*valid
            return torch.einsum('bmk,mkd->bmd',p,self.c).reshape_as(q)
        if self.kind in VARIANTS and not learning:
            s2=self.a.sigma**2*self.k
            masked=self.kind in ('energy_m','energy_mn','energy_mnc','energy_mn_nohebb')
            normalized=self.kind in ('energy_n','energy_mn','energy_mnc','energy_mn_nohebb')
            if self.kind == 'energy_mnc':
                cov=self.cross/max(1,self.n-1)
                # Cross-unit linear conditional predictor, fitted online from clean inputs.
                block=torch.arange(self.d,device=q.device)//self.k
                off=(block[:,None]!=block[None,:])
                # Per-query ridge regression on observed coordinates only.
                obs=keep.float(); C=cov[None]*obs[:,:,None]*obs[:,None,:]
                C=C+self.a.ridge*torch.eye(self.d,device=q.device)[None]
                coef=torch.linalg.solve(C,((q-self.mean)*obs).unsqueeze(-1)).squeeze(-1)
                context=(coef@(cov*off))+self.mean
                context=context.reshape_as(x)
            for _ in range(self.a.steps):
                dist=self.distances(z,mask if masked else None)
                logits=-dist/(2*s2)+self.w.clamp_min(1e-12).log()[None]
                p=(logits.masked_fill(~valid,-1e9).softmax(-1) if normalized else logits.exp())*valid
                grad=(p.sum(-1,keepdim=True)*z-torch.einsum('bmk,mkd->bmd',p,self.c))/s2
                grad=grad+self.a.gamma*mask*(z-x)
                if self.kind == 'energy_mnc':
                    grad=grad+self.a.coupling*(~mask)*(z-context)
                z=z-self.a.step_size*grad.clamp(-5,5)
            return z.reshape_as(q)
        # Gradient descent on Gaussian-well energy plus observed-coordinate fidelity.
        s2=self.a.sigma**2*self.k
        for _ in range(1 if self.kind=='one_step' else self.a.steps):
            p=torch.exp(-self.distances(z)/(2*s2))*self.w*valid
            grad=(p.sum(-1,keepdim=True)*z-torch.einsum('bmk,mkd->bmd',p,self.c))/s2+self.a.gamma*mask*(z-x)
            z=z-self.a.step_size*grad.clamp(-5,5)
        return z.reshape_as(q)
    def bytes(self): return sum(t.numel()*t.element_size() for t in (self.c,self.w,self.count)) + (4*(self.d*self.d+self.d) if self.kind=='energy_mnc' else 0)

class FKM:
    """Regularized continuous-valued Flexible Kernel Memory adaptation.

    Global reservoir; Gaussian kernel; identity output nonlinearity;
    same soft observed-coordinate fidelity as iterative Hopfield.
    The allocated float32 pattern bank AND inverse Gram matrix count
    against the budget. Rebuild the inverse lazily after mutations,
    before retrieval, so repeated queries never redo the factorization.
    """
    def __init__(self,a,d,kind,seed):
        from math import isqrt
        self.a=a; self.d=d; self.rng=np.random.default_rng(seed)
        self.n=0; self.dirty=True
        # 4*(C*d + C*C) + 8 <= budget (8-byte occupancy counter).
        slots=(a.budget-8)//4
        if slots<d+1: raise ValueError('FKM budget too small for one pattern')
        self.cap=(isqrt(d*d+4*slots)-d)//2
        self.c=torch.zeros(self.cap,d,device=a.device,dtype=torch.float32)
        self.inv=torch.zeros(self.cap,self.cap,device=a.device,dtype=torch.float32)
        self.count=torch.zeros((),device=a.device,dtype=torch.int64)
        self.reg=1e-3
    @torch.no_grad()
    def update(self,x):
        self.n+=1
        j=self.n-1 if self.n<=self.cap else int(self.rng.integers(self.n))
        if j<self.cap:
            self.c[j].copy_(x.reshape(-1,self.d)[0])
            self.count.fill_(min(self.n,self.cap))
            self.dirty=True
    @torch.no_grad()
    def prepare_retrieval(self):
        if not self.dirty: return
        n=int(self.count)
        if n==0: return
        # Double precision temporary factorization; persistent storage is float32.
        c=self.c[:n].double()
        sq=c.square().sum(-1)
        dist=(sq[:,None]+sq[None,:]-2*(c@c.T)).clamp_min_(0)
        gram=torch.exp(-dist/(2*self.a.sigma**2*self.d))
        gram.diagonal().fill_(1+self.reg)
        inverse=torch.cholesky_inverse(torch.linalg.cholesky(gram))
        self.inv[:n,:n].copy_(inverse)
        self.dirty=False
    @torch.no_grad()
    def retrieve(self,q,keep):
        self.prepare_retrieval()
        n=int(self.count)
        if n==0: return q.clone()
        c=self.c[:n]; inv=self.inv[:n,:n]
        norms=c.square().sum(-1)
        z=q.clone()
        for _ in range(self.a.steps):
            # Full-dimensional Gaussian kernel, as in the proposed formulation.
            dist=(z.square().sum(-1,keepdim=True)+norms[None]-2*(z@c.T)).clamp_min_(0)
            k=torch.exp(-dist/(2*self.a.sigma**2*self.d))
            prediction=(k@inv)@c
            z=torch.where(keep,(prediction+self.a.gamma*q)/(1+self.a.gamma),prediction)
        return z
    def bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.c,self.inv,self.count))

class AE:
    def __init__(self,a,d,kind,seed):
        self.a=a; self.kind=kind; self.rng=np.random.default_rng(seed); self.g=torch.Generator().manual_seed(seed); self.n=0
        # SGD without momentum: no persistent optimizer tensors.
        reserve=int(a.budget*a.replay_fraction) if kind=='ae_replay' else 0
        h=max(1,( (a.budget-reserve)//4-d)//(2*d+1)); h=min(h,a.ae_width)
        self.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,d)).to(a.device); self.opt=torch.optim.SGD(self.net.parameters(),lr=a.lr)
        self.cap=reserve//(4*d); self.buf=torch.zeros(self.cap,d,device=a.device)
    def update(self,x):
        self.n+=1; y=x
        if self.cap and self.n>1:
            ids=self.rng.integers(min(self.n-1,self.cap),size=min(self.a.replay_batch,self.n-1)); y=torch.cat([x,self.buf[ids]])
        for _ in range(self.a.ae_updates):
            q,_=corrupt(y.cpu(),self.a.train_noise,self.a.train_mask,self.g); self.opt.zero_grad(); F.mse_loss(self.net(q.to(y.device)),y).backward(); self.opt.step()
        if self.cap:
            j=self.n-1 if self.n<=self.cap else int(self.rng.integers(self.n))
            if j<self.cap:self.buf[j]=x[0]
    @torch.no_grad()
    def retrieve(self,q,keep): return self.net(q)
    def bytes(self): return 4*sum(p.numel() for p in self.net.parameters())+4*self.buf.numel()


class RunningMean:
    def __init__(self,a,d,kind,seed):
        self.mean=torch.zeros(d,device=a.device); self.count=torch.zeros((),dtype=torch.int64,device=a.device)
    @torch.no_grad()
    def update(self,x):
        self.count.add_(1); self.mean.add_((x.reshape(-1)-self.mean)/int(self.count))
    @torch.no_grad()
    def retrieve(self,q,keep): return self.mean.expand_as(q)
    def bytes(self): return self.mean.numel()*self.mean.element_size()+8
