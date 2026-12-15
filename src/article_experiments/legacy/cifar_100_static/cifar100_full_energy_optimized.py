#!/usr/bin/env python3
"""Static CIFAR100: full multidimensional Energy CNN, fixed and Hebbian."""
import argparse, copy, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SIZES={'tiny':8,'small':16,'medium':32}
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
def sync(d):
    if d.type=='mps': torch.mps.synchronize()
    elif d.type=='cuda': torch.cuda.synchronize()

def save_csv(path, rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

class Bank(nn.Module):
    def __init__(self,n,d,m,a):
        super().__init__(); self.a=a; self.m=m
        self.register_buffer('centers',torch.zeros(n,m,d))
        self.register_buffer('weights',torch.full((n,m),a.strength/m))
        self.register_buffer('sigma',torch.ones(n,1))
    @torch.no_grad()
    def initialize(self,u):
        # CPU farthest-point sampling, independent deterministic start per neuron.
        u=u.cpu(); cs=[]; ss=[]
        for i in range(len(self.weights)):
            ids=[i*7919%len(u)]; dist=(u-u[ids[0]]).square().sum(-1)
            for _ in range(1,self.m):
                j=int(dist.argmax()); ids.append(j); dist=torch.minimum(dist,(u-u[j]).square().sum(-1))
            c=u[ids]; sep=torch.cdist(c,c); sep.fill_diagonal_(float('inf')); spacing=float(sep.min())
            if spacing<=1e-6: raise ValueError('Insufficient distinct initialization cues')
            cs.append(c); ss.append(spacing*self.a.sigma_ratio)
        self.centers.copy_(torch.stack(cs)); self.sigma.copy_(torch.tensor(ss)[:,None])
    def relax(self,u):
        # [N,B,D] states; squared distances and weighted centers via batched matmul.
        # Avoids allocating [B,N,M,D] tensors during backpropagation.
        c=self.centers; w=self.weights[:,None,:]; s2=self.sigma.square()[:,None,:]
        v=u[None].expand(len(c),-1,-1); z=v
        cn=c.square().sum(-1)[:,None,:]; ct=c.transpose(1,2)
        dt=(1/(self.a.gamma+self.weights.sum(-1)/self.sigma[:,0].square())).clamp(max=self.a.dt)[:,None,None]
        for _ in range(self.a.steps):
            dist=(z.square().sum(-1,keepdim=True)+cn-2*torch.bmm(z,ct)).clamp_min(0)
            q=w*torch.exp(-.5*dist/s2)
            grad=(q.sum(-1,keepdim=True)*z-torch.bmm(q,c))/s2
            z=z-dt*(grad+self.a.gamma*(z-v))
        return z
    def coefficients(self,u):
        # z = a*u + sum_j b_j*c_j. All iterative operations are in well space.
        c=self.centers; w=self.weights[:,None,:]; s2=self.sigma.square()[:,None,:]
        gram=torch.bmm(c,c.transpose(1,2))
        uc=torch.matmul(u,c.transpose(1,2))
        uu=u.square().sum(-1)[None,:,None]
        cc=gram.diagonal(dim1=-2,dim2=-1)[:,None,:]
        dt=(1/(self.a.gamma+self.weights.sum(-1)/self.sigma[:,0].square())).clamp(max=self.a.dt)[:,None,None]
        a=torch.ones_like(uc[:,:,:1]); b=torch.zeros_like(uc)
        for _ in range(self.a.steps):
            bg=torch.bmm(b,gram)
            zc=a*uc+bg
            zz=a.square()*uu+2*a*(b*uc).sum(-1,keepdim=True)+(b*bg).sum(-1,keepdim=True)
            dist=(zz+cc-2*zc).clamp_min(0)
            q=w*torch.exp(-.5*dist/s2)
            factor=1-dt*(self.a.gamma+q.sum(-1,keepdim=True)/s2)
            a=factor*a+dt*self.a.gamma
            b=factor*b+dt*q/s2
        return a,b

    @torch.no_grad()
    def adapt(self,u):
        a=self.a; dev=self.centers.device
        # Sequential CPU updates, with relaxed post states computed per batch.
        b=copy.deepcopy(self).cpu(); cap=self.m*a.capacity_factor
        if b.centers.shape[1]<cap:
            pad=cap-b.centers.shape[1]; b.centers=F.pad(b.centers,(0,0,0,pad)); b.weights=F.pad(b.weights,(0,pad))
        c,w,s=b.centers,b.weights,b.sigma
        for batch in u.cpu().split(a.batch_size):
            post=b.relax(batch).transpose(0,1)
            for x,z in zip(batch,post):
                active=w>0; free=~active
                dist=(x-c).square().sum(-1)
                ii=((dist.masked_fill(~active,float('inf')).min(-1).values>(a.novelty*s[:,0]).square())&free.any(-1)).nonzero().flatten()
                jj=free.long().argmax(-1)[ii]; c[ii,jj]=x; w[ii,jj]=a.birth_weight
                pre=torch.exp(-.5*(x-c).square().sum(-1)/s.square())
                p=torch.exp(-.5*(z[:,None]-c).square().sum(-1)/s.square())
                w.mul_(1-a.decay); w.add_(a.hebb_eta*pre*((1-a.rho)*p+a.rho*pre)*(w>0)); w.clamp_(max=a.max_weight)
        self.centers=c.to(dev); self.weights=w.to(dev)

class CNN(nn.Module):
    def __init__(self,size,m,a):
        super().__init__(); self.a=a; w=SIZES[size]; cs=[w*2**i for i in range(4)]; n=w*4
        self.convs=nn.ModuleList([nn.Conv2d(ci,co,3,padding=1) for ci,co in zip([3]+cs,cs)])
        self.norms=nn.ModuleList([nn.GroupNorm(1,co) for co in cs])
        self.projection=nn.Linear(cs[-1],n); self.norm=nn.LayerNorm(n); self.head=nn.Linear(n,100)
        self.banks=nn.ModuleList([Bank(co,9*ci,m,a) for ci,co in zip([3]+cs,cs)]+[Bank(n,cs[-1],m,a)]) if m else nn.ModuleList()
    def patches(self,x):
        return F.unfold(x,3,padding=1).transpose(1,2).reshape(-1,9*x.shape[1])
    def project(self,u,bank,weight,bias):
        # Chunk spatial positions; recompute relaxation during backward to save memory.
        from torch.utils.checkpoint import checkpoint
        def compute(v,w,bias):
            a,b=bank.coefficients(v)
            # Project the relaxed state directly, without materializing [N,B,D].
            uw=F.linear(v,w).T
            cw=(bank.centers*w[:,None,:]).sum(-1)
            correction=(b*cw[:,None,:]).sum(-1)
            return (((1-self.a.alpha)+self.a.alpha*a.squeeze(-1))*uw+self.a.alpha*correction).T+bias
        if self.a.alpha==0:
            return F.linear(u,weight,bias)
        return torch.cat([checkpoint(compute,v,weight,bias,use_reentrant=False) if torch.is_grad_enabled() else compute(v,weight,bias) for v in u.split(self.a.patch_chunk)],0)
    def block(self,x,i):
        conv=self.convs[i]
        if not len(self.banks): y=conv(x)
        else:
            y=self.project(self.patches(x),self.banks[i],conv.weight.flatten(1),conv.bias)
            y=y.reshape(x.shape[0],x.shape[2],x.shape[3],conv.out_channels).permute(0,3,1,2)
        return F.avg_pool2d(torch.tanh(self.norms[i](y)),2)
    def features(self,x):
        for i in range(4): x=self.block(x,i)
        return x.mean((2,3))
    def forward(self,x):
        u=self.features(x)
        h=self.project(u,self.banks[4],self.projection.weight,self.projection.bias) if len(self.banks) else self.projection(u)
        return self.head(torch.tanh(.6*self.norm(h)))
    @torch.no_grad()
    def update_banks(self,loader,d,limit,initialize=False):
        self.eval()
        # Sequential layer updates: sample one spatial patch per image per layer.
        # Same image subset for each layer, deterministic spatial sampling.
        for i,bank in enumerate(self.banks):
            if loader.generator is not None: loader.generator.manual_seed(7919)
            chunks=[]; count=0; gen=torch.Generator().manual_seed(7919+i)
            for x,_ in loader:
                x=x[:limit-count].to(d)
                for j in range(min(i,4)): x=self.block(x,j)
                if i<4:
                    p=F.unfold(x,3,padding=1).transpose(1,2)
                    ids=torch.randint(p.shape[1],(len(x),),generator=gen).to(d)
                    u=p[torch.arange(len(x),device=d),ids]
                else: u=x.mean((2,3))
                chunks.append(u.cpu()); count+=len(u)
                if count>=limit: break
            u=torch.cat(chunks)
            if initialize: bank.initialize(u)
            else: bank.adapt(u)
            print(f'  layer={i+1} {"initialized" if initialize else "adapted"} cues={len(u)}',flush=True)

@torch.no_grad()
def evaluate(model,loader,d):
    model.eval(); n=k=0
    for x,y in loader:
        y=y.to(d); k+=int((model(x.to(d)).argmax(-1)==y).sum()); n+=len(y)
    return k/n

def run(a,size,m,mode,s,train,val,test,plain,d,root,warm=None):
    seed(s); model=CNN(size,m,a).to(d); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
    out=root/f'{size}_{mode}_m{m}_seed{s}'; out.mkdir(exist_ok=True)
    rows=[]; bp=hebb=init=0.; shared=None; start=1
    if warm is not None:
        model.load_state_dict(warm['model']); opt.load_state_dict(copy.deepcopy(warm['opt'])); sched.load_state_dict(warm['sched']); rows=copy.deepcopy(warm['rows']); bp=warm['bp']; init=warm['init']; start=a.hebb_epoch+1
    elif m:
        t=time.perf_counter(); model.update_banks(plain,d,a.init_samples,initialize=True); sync(d); init=time.perf_counter()-t
    for ep in range(start,a.epochs+1):
        seed(s*100000+ep)
        if mode=='hebbian' and (ep-start)%a.hebb_interval==0:
            t=time.perf_counter(); ad=torch.utils.data.DataLoader(plain.dataset,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(s*100000+ep+999))
            model.update_banks(ad,d,a.adapt_samples); sync(d); hebb+=time.perf_counter()-t
        loader=torch.utils.data.DataLoader(train,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(s*100000+ep))
        model.train(); sync(d); t=time.perf_counter(); n=k=0; loss_sum=0.
        for x,y in loader:
            x,y=x.to(d),y.to(d); opt.zero_grad(set_to_none=True); logits=model(x); loss=F.cross_entropy(logits,y); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); n+=len(y); k+=int((logits.detach().argmax(-1)==y).sum()); loss_sum+=float(loss.detach())*len(y)
        sched.step(); sync(d); bp+=time.perf_counter()-t
        va=evaluate(model,val,d); rows.append(dict(epoch=ep,train_acc=k/n,val_acc=va,train_loss=loss_sum/n,bp_seconds=bp,hebb_seconds=hebb)); save_csv(out/'history.csv',rows)
        print(f'{out.name} epoch={ep}/{a.epochs} train={100*k/n:.2f}% val={100*va:.2f}%',flush=True)
        if mode=='fixed' and ep==a.hebb_epoch:
            shared=dict(model=copy.deepcopy(model.state_dict()),opt=copy.deepcopy(opt.state_dict()),sched=copy.deepcopy(sched.state_dict()),rows=copy.deepcopy(rows),bp=bp,init=init); torch.save(shared,out/'warmup.pt')
    torch.save(model.state_dict(),out/'last.pt'); te=evaluate(model,test,d)
    x=next(iter(test))[0].to(d); times=[]
    with torch.inference_mode():
        for _ in range(3): model(x)
        sync(d)
        for _ in range(5):
            t=time.perf_counter(); model(x); sync(d); times.append(time.perf_counter()-t)
    pb=sum(p.numel()*p.element_size() for p in model.parameters()); bb=sum(b.numel()*b.element_size() for b in model.buffers())
    r=dict(size=size,model=mode,wells=m,seed=s,train_acc=rows[-1]['train_acc'],val_acc=rows[-1]['val_acc'],test_acc=te,trainable_params=sum(p.numel() for p in model.parameters()),parameter_bytes=pb,buffer_bytes=bb,model_tensor_bytes=pb+bb,active_centers=sum(int((b.weights>0).sum()) for b in model.banks),init_seconds=init,bp_seconds=bp,hebb_seconds=hebb,total_training_seconds=init+bp+hebb,inference_ms_per_sample=1000*float(np.median(times))/len(x))
    (out/'metrics.json').write_text(json.dumps(r,indent=2)); return r,shared

def main():
    p=argparse.ArgumentParser(); p.add_argument('--sizes',default='tiny,small,medium'); p.add_argument('--wells',default='4,8,16,32'); p.add_argument('--seeds',default='0'); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/cifar100_full_energy_optimized'); p.add_argument('--device',default='auto'); p.add_argument('--smoke',action='store_true')
    for k,v in dict(epochs=200,batch_size=64,hebb_epoch=120,hebb_interval=10,steps=8,capacity_factor=2,init_samples=1024,adapt_samples=512,threads=4,patch_chunk=1024).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lr=.001,weight_decay=.0001,alpha=.5,strength=.2,gamma=1.2,dt=.04,sigma_ratio=.2,hebb_eta=.0001,rho=.95,novelty=2.,decay=.0001,birth_weight=.001,max_weight=.1).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    a=p.parse_args(); sizes=a.sizes.split(','); wells=list(map(int,a.wells.split(','))); assert all(x in SIZES for x in sizes) and min(wells)>=2 and 0<a.hebb_epoch<a.epochs and a.hebb_interval>0 and a.capacity_factor>=1 and a.init_samples>=max(wells) and a.adapt_samples>0 and 0<=a.alpha<=1 and 0<=a.rho<=1
    torch.set_num_threads(a.threads); d=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    if (root/'summary.csv').exists(): raise SystemExit('Output already contains results; choose a fresh --out directory.')
    (root/'config.json').write_text(json.dumps(vars(a),indent=2)); results=[]
    if not a.smoke:
        from torchvision import datasets,transforms
        norm=transforms.Normalize((.5071,.4867,.4408),(.2675,.2565,.2761)); plain_t=transforms.Compose([transforms.ToTensor(),norm]); aug=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),norm]); raw=datasets.CIFAR100(a.data,train=True,download=True,transform=plain_t); augmented=datasets.CIFAR100(a.data,train=True,transform=aug); testds=datasets.CIFAR100(a.data,train=False,download=True,transform=plain_t)
    for s in map(int,a.seeds.split(',')):
        if a.smoke:
            seed(s); train=valds=testds=ad=torch.utils.data.TensorDataset(torch.randn(max(16,max(wells)+1),3,32,32),torch.randint(100,(max(16,max(wells)+1),)))
        else:
            rng=np.random.default_rng(s); labels=np.array(raw.targets); ti=[]; vi=[]
            for c in range(100):
                ids=rng.permutation(np.flatnonzero(labels==c)); ti.extend(ids[:50]); vi.extend(ids[50:100])
            ti=rng.permutation(ti).tolist(); vi=rng.permutation(vi).tolist(); np.savez(root/f'split_seed{s}.npz',train=ti,val=vi); train=torch.utils.data.Subset(augmented,ti); valds=torch.utils.data.Subset(raw,vi); ad=torch.utils.data.Subset(raw,ti)
        val=torch.utils.data.DataLoader(valds,batch_size=a.batch_size); test=torch.utils.data.DataLoader(testds,batch_size=a.batch_size); plain=torch.utils.data.DataLoader(ad,batch_size=a.batch_size)
        for size in sizes:
            r,_=run(a,size,0,'cnn',s,train,val,test,plain,d,root); results.append(r); save_csv(root/'summary.csv',results)
            for m in wells:
                r,warm=run(a,size,m,'fixed',s,train,val,test,plain,d,root); results.append(r); save_csv(root/'summary.csv',results)
                r,_=run(a,size,m,'hebbian',s,train,val,test,plain,d,root,warm); results.append(r); save_csv(root/'summary.csv',results)
if __name__=='__main__': main()
