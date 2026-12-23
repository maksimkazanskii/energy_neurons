"""Task-free, label-free associative memory benchmark. Python 3.10+, torch, torchvision, numpy."""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def embeddings(a):
    if a.dataset=='cifar100':
        cache=Path(a.cache or 'cache/cifar100_train_16_chw.pt')
        if cache.exists():
            x=torch.load(cache,map_location='cpu',weights_only=True).float()
        else:
            from torchvision import datasets, transforms
            transform=transforms.Compose([transforms.Resize((16,16),antialias=True),transforms.ToTensor()])
            ds=datasets.CIFAR100(a.data,train=True,download=True,transform=transform)
            x=torch.cat([v.flatten(1) for v,_ in torch.utils.data.DataLoader(ds,batch_size=256)])
            cache.parent.mkdir(parents=True,exist_ok=True)
            torch.save(x,cache)
        if x.shape!=(50000,768) or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
            raise ValueError('Expected raw CIFAR-100 training pixels [50000,768]')
        return x
    import math
    side=math.isqrt(a.dim)
    if side*side != a.dim:
        raise ValueError('--dim must be a perfect square for raw pixels')
    cache=Path(a.cache or f'cache/omniglot_raw_{side}x{side}.pt')
    if cache.exists():
        print(f'Loading cached raw pixels: {cache}', flush=True)
        x=torch.load(cache,map_location='cpu',weights_only=True).float()
        if x.ndim!=2 or x.shape[1]!=a.dim or x.min()<0 or x.max()>1:
            raise ValueError('Invalid raw pixel cache; use a new cache path')
        return x
    from torchvision import datasets, transforms
    transform=transforms.Compose([transforms.Grayscale(1),transforms.Resize((side,side),antialias=True),transforms.ToTensor()])
    ds=torch.utils.data.ConcatDataset([datasets.Omniglot(a.data,background=b,download=True,transform=transform) for b in (True,False)])
    print(f'Extracting {len(ds):,} raw {side}x{side} pixel vectors on CPU',flush=True)
    chunks=[]; processed=0; start=time.monotonic()
    for x,_ in torch.utils.data.DataLoader(ds,batch_size=a.extract_batch,num_workers=0):
        chunks.append((1-x).flatten(1)) # ink=1, background=0
        processed+=len(x); elapsed=max(time.monotonic()-start,1e-9)
        print(f'Pixels: {processed:,}/{len(ds):,} ({100*processed/len(ds):.1f}%) | {processed/elapsed:.1f} images/s',flush=True)
    x=torch.cat(chunks); cache.parent.mkdir(parents=True,exist_ok=True); torch.save(x,cache)
    print(f'Saved raw pixels: {cache} | shape={tuple(x.shape)}',flush=True)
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
        # Fix the RMS allocation threshold at the previous reference value
        # for the new EN solver. Keep original coupling for RBF and controls.
        radius = self.a.novelty*self.a.sigma
        if self.kind.startswith("energy") and self.a.solver=="fp":
            radius=self.a.alloc_rms
        for i in range(self.m):
            n=int(self.count[i]); j=int(idx[i]); new=n==0 or ((self.kind!='fixed' or self.n<=self.a.warmup) and nearest[i]>radius**2*self.k)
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
        if self.kind in (*VARIANTS, 'energy'):
            s2=self.a.sigma**2*self.k
            masked=self.kind in ('energy_m','energy_mn','energy_mnc','energy_mn_nohebb')
            normalized=self.kind in ('energy_n','energy_mn','energy_mnc','energy_mn_nohebb')
            if self.kind == 'energy_mnc' and not learning:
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
                if self.a.solver=='fp':
                    # Appendix D only. S is the total well activation (1 for
                    # normalized variants). The observed-coordinate target
                    # is (S*mu + gamma*s2*x)/(S + gamma*s2).
                    if self.kind=='energy_mnc':
                        raise ValueError('Cross-unit MNC is outside the Appendix D suite')
                    live=valid.any(-1)[None,:,None]
                    logits=logits.masked_fill(~valid,-torch.inf)
                    logits=torch.where(live,logits,0.)
                    prob=logits.softmax(-1)
                    mu=torch.einsum('bmk,mkd->bmd',prob,self.c)
                    if self.a.gamma>0:
                        if normalized:
                            blend=1/(1+self.a.gamma*s2)
                        else:
                            import math
                            blend=torch.sigmoid(torch.logsumexp(logits,-1,keepdim=True)
                                                -math.log(self.a.gamma*s2))
                        mu=torch.where(mask,x+blend*(mu-x),mu)
                    z=torch.where(live,mu,z)
                    continue
                p=(logits.masked_fill(~valid,-1e9).softmax(-1) if normalized else logits.exp())*valid
                grad=(p.sum(-1,keepdim=True)*z-torch.einsum('bmk,mkd->bmd',p,self.c))/s2
                grad=grad+self.a.gamma*mask*(z-x)
                if self.kind == 'energy_mnc' and not learning:
                    grad=grad+self.a.coupling*(~mask)*(z-context)
                if self.a.solver == 'scaled':
                    # Diagonal scaling by local total force coefficient.
                    # At fixed activations this is a convex interpolation.
                    rate=p.sum(-1,keepdim=True)/s2+self.a.gamma*mask
                    if self.kind=='energy_mnc' and not learning:
                        rate=rate+self.a.coupling*(~mask)
                    z=z-0.8*grad/rate.clamp_min(1e-12)
                else:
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

def run(a,x,seed):
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    ids=torch.randperm(len(x),generator=g)[:a.memories]; x=x[ids]; d=x.shape[1]
    # Data-independent random orthogonal projection; no fitting on future observations.
    if d>a.dim:
        p=torch.linalg.qr(torch.randn(d,a.dim,generator=g),mode='reduced').Q; x=x@p
    x=F.normalize(x,dim=1)*x.shape[1]**.5; d=x.shape[1]; assert d%a.units==0
    checkpoints=sorted(set([n for n in a.checkpoints if n<=len(x)]+[len(x)])); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for kind in a.models:
        torch.manual_seed(seed)
        model=type('Identity',(),{})() if kind=='identity' else AE(a,d,kind,seed) if kind.startswith('ae') else FKM(a,d,kind,seed) if kind=='fkm' else Bank(a,d,kind,seed)
        if kind=='identity':
            model.update=lambda x: None; model.retrieve=lambda q,k:q; model.bytes=lambda:0
        if model.bytes()>a.budget: raise ValueError(f'{kind}: budget too small ({model.bytes()} bytes)')
        rows=[]; peaks={}; update_time=0
        for i,v in enumerate(x,1):
            t=time.perf_counter(); model.update(v[None].to(a.device)); update_time+=time.perf_counter()-t
            if i not in checkpoints:continue
            # Charge deferred FKM factorization to acquisition, not per-query time.
            if kind=='fkm':
                t=time.perf_counter(); model.prepare_retrieval(); update_time+=time.perf_counter()-t
            # Fixed query subset for each acquisition prefix; evaluate all if eval_limit=0.
            ix=torch.arange(i) if not a.eval_limit else torch.arange(min(i,a.eval_limit)) if i<=a.eval_limit else torch.cat([torch.arange(a.eval_limit//2),torch.randperm(i-a.eval_limit//2,generator=torch.Generator().manual_seed(seed+77))[:a.eval_limit-a.eval_limit//2]+a.eval_limit//2])
            ref=x[:i].to(a.device); target=x[ix]
            for noise in a.noises:
                for mask in a.masks:
                    pairs=[corrupt(v[None],noise,mask,torch.Generator().manual_seed(seed+123+int(j)*1009)) for j,v in zip(ix,target)]; q=torch.cat([p[0] for p in pairs]); k=torch.cat([p[1] for p in pairs]); correct=[]; errors=[]; t=time.perf_counter()
                    for start in range(0,len(ix),a.eval_batch):
                        end=start+a.eval_batch; z=model.retrieve(q[start:end].to(a.device),k[start:end].to(a.device)); truth=target[start:end].to(a.device)
                        if not torch.isfinite(z).all(): raise FloatingPointError(kind)
                        # Oracle gallery used ONLY for evaluation, never by learner.
                        pred=(2*z@ref.T-ref.square().sum(1)).argmax(1).cpu(); correct.extend((pred==ix[start:end]).tolist()); errors.extend((z-truth).square().mean(1).cpu().tolist())
                    elapsed=time.perf_counter()-t; key=(noise,mask); old=peaks.setdefault(key,{})
                    forget=[max(0,old[int(j)]-float(c)) for j,c in zip(ix,correct) if int(j) in old]
                    for j,c in zip(ix,correct):old[int(j)]=max(old.get(int(j),0),float(c))
                    row=dict(model=kind,seed=seed,seen=i,noise=noise,mask=mask,retrieval=np.mean(correct),mse=np.mean(errors),forgetting=np.mean(forget) if forget else 0,bytes=model.bytes(),update_seconds=update_time,query_seconds=elapsed,queries=len(ix)); rows.append(row)
            tmp=out/f'{kind}_{seed}.csv.tmp'
            with open(tmp,'w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
            tmp.replace(out/f'{kind}_{seed}.csv')

