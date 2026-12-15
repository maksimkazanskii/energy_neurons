"""Task-free supervised lifelong IK. Requires numpy and torch. See --help."""
import argparse, csv, json, time, math, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

MODELS='mlp replay ewc rbf fixed hebbian_no_relax no_hebbian full joint'.split()

def loss(p,y,m): return ((p-y).square()*m).sum()/m.sum().clamp_min(1)

class Energy(nn.Module):
    # Each unit has a vector-valued local state and its own Gaussian landscape.
    def __init__(self,a,adaptive,hebb,relax):
        super().__init__(); self.a=a; self.adaptive=adaptive; self.hebb=hebb; self.relax=relax
        u,d,k=a.units,a.state_dim,a.components
        self.proj=nn.Linear(45,u*d); self.head=nn.Sequential(nn.Linear(u*d,a.width),nn.ReLU(),nn.Linear(a.width,12))
        self.register_buffer('centers',torch.zeros(u,k,d)); self.register_buffer('weights',torch.zeros(u,k)); self.register_buffer('active',torch.zeros(u,k,dtype=torch.bool))
    def states(self,x): return torch.tanh(self.proj(x)).reshape(-1,self.a.units,self.a.state_dim)
    def phi(self,z): return torch.exp(-(z[:,:,None,:]-self.centers[None]).square().sum(-1)/(2*self.a.sigma**2))*self.active
    def settle(self,u):
        z=u; a=self.a
        if self.relax:
            for _ in range(a.steps):
                v=self.phi(z)*self.weights
                grad=(a.gamma*(z-u)+a.kappa*z+ (v[...,None]*(z[:,:,None,:]-self.centers[None])).sum(2)/a.sigma**2)
                z=z-a.step_size*grad.clamp(-2,2)
        return z
    def forward(self,x):
        u=self.states(x); z=self.settle(u); return self.head(((1-self.a.alpha)*u+self.a.alpha*z).flatten(1))
    @torch.no_grad()
    def local(self,x):
        u=self.states(x); a=self.a
        # Fixed models initialize on the first batch only; adaptive models allocate on novelty.
        if self.adaptive or not self.active.any():
            for sample in u:
                dist=(self.centers-sample[:,None]).square().sum(-1).masked_fill(~self.active,float('inf'))
                slot=(~self.active).int().argmax(1); ok=(~self.active).any(1)&(dist.min(1).values>(a.novelty*a.sigma)**2)
                ids=torch.where(ok)[0]; self.centers[ids,slot[ids]]=sample[ids]; self.weights[ids,slot[ids]]=a.initial_weight; self.active[ids,slot[ids]]=True
        if self.hebb:
            z=self.settle(u); p=self.phi(u); q=self.phi(z)
            self.weights.mul_(1-a.decay).add_(a.hebb_eta*(p*(a.rho*p+(1-a.rho)*q)).mean(0)).clamp_(0,a.max_weight)

class RBF(nn.Module):
    def __init__(self,a):
        super().__init__(); self.a=a; self.register_buffer('centers',torch.zeros(a.rbf_capacity,45)); self.register_buffer('n',torch.zeros((),dtype=torch.long)); self.linear=nn.Linear(a.rbf_capacity+45,12)
    def forward(self,x):
        p=torch.exp(-torch.cdist(x,self.centers).square()/(2*self.a.rbf_sigma**2)); p=p*(torch.arange(len(self.centers),device=x.device)<self.n); return self.linear(torch.cat([x,p],1))
    @torch.no_grad()
    def local(self,x):
        for v in x:
            n=int(self.n); 
            if n==len(self.centers): break
            if n==0 or (self.centers[:n]-v).square().sum(1).min()>self.a.rbf_sigma**2:
                self.centers[n]=v; self.n+=1

def make(name,a):
    if name=='rbf': return RBF(a)
    if name in ['fixed','hebbian_no_relax','no_hebbian','full']: return Energy(a,name!='fixed',name in ['hebbian_no_relax','full'],name!='hebbian_no_relax')
    return nn.Sequential(nn.Linear(45,a.width),nn.ReLU(),nn.Linear(a.width,a.width),nn.ReLU(),nn.Linear(a.width,12))

@torch.no_grad()
def errors(model,x,y,m,robot,nr,batch):
    sums=np.zeros(nr); counts=np.zeros(nr); cart=np.zeros(nr)
    for i in range(0,len(x),batch):
        xx=x[i:i+batch]; yy=y[i:i+batch]; mm=m[i:i+batch]; p=model(xx); e=((p-yy).square()*mm).sum(1)/mm.sum(1).clamp_min(1)
        # Vectorized planar FK, using descriptors from the generator.
        q=p.reshape(-1,6,2); typ=xx[:,2:14].reshape(-1,6,2); L=xx[:,14:20]; O=xx[:,20:26]; A=xx[:,26:32]; angle=torch.zeros(len(xx),device=xx.device); pos=torch.zeros(len(xx),2,device=xx.device)
        for j in range(6):
            r=typ[:,j,0]; pr=typ[:,j,1]; angle=angle+r*(torch.atan2(q[:,j,0],q[:,j,1])+O[:,j]); ang=angle+pr*A[:,j]; length=r*L[:,j]+pr*(L[:,j]+q[:,j,0]+O[:,j]); pos+=length[:,None]*torch.stack([ang.cos(),ang.sin()],1)
        ce=(pos-xx[:,:2]).norm(dim=1); ids=robot[i:i+batch]; sums+=np.bincount(ids,weights=e.cpu().numpy(),minlength=nr); cart+=np.bincount(ids,weights=ce.cpu().numpy(),minlength=nr); counts+=np.bincount(ids,minlength=nr)
    return sums/counts.clip(1),cart/counts.clip(1)

def run(name,a,d,seed,device,out):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); model=make(name,a).to(device); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    X,Y,M=[torch.from_numpy(d['train_'+k]).to(device) for k in ['x','y','mask']]; order=d['stream_order'].copy(); rid=d['train_robot']; nr=int(rid.max())+1
    V=[torch.from_numpy(d['val_'+k]).to(device) for k in ['x','y','mask']]; T=[torch.from_numpy(d['test_'+k]).to(device) for k in ['x','y','mask']]
    if name=='joint': order=rng.permutation(order)
    seen=np.zeros(nr,int); best=np.full(nr,np.inf); reservoir=[]; total=0; hist=[]; per=[]; online=0.; online_count=0; start=time.perf_counter(); update=0.; fisher=[torch.zeros_like(p) for p in model.parameters()]; anchor=[p.detach().clone() for p in model.parameters()]; accum=[torch.zeros_like(p) for p in model.parameters()]; nf=0
    for epoch in range(a.joint_epochs if name=='joint' else 1):
        if epoch: order=rng.permutation(order)
        for i in range(0,len(order),a.batch_size):
            ids=order[i:i+a.batch_size]; ix=torch.as_tensor(ids,device=device); x,y,m=X[ix],Y[ix],M[ix]; t=time.perf_counter()
            with torch.no_grad(): pre=loss(model(x),y,m).item(); online+=pre*float(m.sum()); online_count+=float(m.sum())
            if name=='replay' and reservoir:
                replay=rng.choice(reservoir,min(a.replay_batch,len(reservoir)),replace=False); j=torch.as_tensor(replay,device=device); x=torch.cat([x,X[j]]); y=torch.cat([y,Y[j]]); m=torch.cat([m,M[j]])
            opt.zero_grad(); l=loss(model(x),y,m)
            if name=='ewc': l=l+a.ewc_lambda/2*sum((f*(p-b).square()).sum() for p,b,f in zip(model.parameters(),anchor,fisher))
            l.backward()
            if name=='ewc':
                for f,p in zip(accum,model.parameters()): f.add_(p.grad.detach().square())
                nf+=1
            opt.step()
            if hasattr(model,'local'): model.local(X[ix])
            if name=='replay':
                for k in ids:
                    total+=1
                    if len(reservoir)<a.replay_capacity: reservoir.append(int(k))
                    else:
                        j=int(rng.integers(total));
                        if j<a.replay_capacity: reservoir[j]=int(k)
            if name=='ewc' and ((i//a.batch_size+1)%a.ewc_interval==0):
                for f,g,b,p in zip(fisher,accum,anchor,model.parameters()): f.mul_(a.ewc_decay).add_(g/max(nf,1)); g.zero_(); b.copy_(p.detach())
                nf=0
            update+=time.perf_counter()-t; np.add.at(seen,rid[ids],1)
            if (i//a.batch_size+1)%a.eval_every==0 or i+len(ids)==len(order):
                e,c=errors(model,*V,d['val_robot'],nr,a.eval_batch); active=seen>0; best[active]=np.minimum(best[active],e[active]); forget=float((e[active]-best[active]).mean()); n=epoch*len(order)+i+len(ids)
                row=dict(model=name,seed=seed,examples=n,seen_robots=int(active.sum()),online_mse=online/online_count,val_mse=float(e[active].mean()),val_cartesian=float(c[active].mean()),forgetting=forget,unseen_mse=float(e[~active].mean()) if (~active).any() else float('nan'),update_seconds=update,elapsed_seconds=time.perf_counter()-start); hist.append(row)
                per.extend(dict(examples=n,robot=j,seen=int(seen[j]),mse=e[j],cartesian=c[j]) for j in range(nr)); print(f'{name} seed={seed} n={n} robots={active.sum()} online={row["online_mse"]:.5f} val={row["val_mse"]:.5f} forget={forget:.5f}',flush=True)
    e,c=errors(model,*T,d['test_robot'],nr,a.eval_batch); final=dict(hist[-1],test_mse=float(e.mean()),test_cartesian=float(c.mean()),memory_bytes=sum(p.numel()*p.element_size() for p in list(model.parameters())+list(model.buffers()))+len(reservoir)*(45+12+12)*4,components=int(model.active.sum()) if isinstance(model,Energy) else int(model.n) if isinstance(model,RBF) else 0)
    if name=='ewc': final['memory_bytes']+=sum(p.numel()*p.element_size() for p in fisher+anchor+accum)
    path=out/f'{name}_seed{seed}'; path.mkdir(exist_ok=True)
    for filename,rows in [('history.csv',hist),('per_robot.csv',per),('summary.csv',[final])]:
        with (path/filename).open('w') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    torch.save(model.state_dict(),path/'model.pt'); print('FINAL',final,flush=True); return final

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',required=True); p.add_argument('--out',default='results/lifelong_robotics'); p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--device',default='auto');
    for k,v in dict(batch_size=32,width=128,units=32,state_dim=4,components=16,steps=4,eval_every=100,eval_batch=2048,threads=4,replay_capacity=1024,replay_batch=32,ewc_interval=100,rbf_capacity=1024,joint_epochs=1).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lr=.001,sigma=.35,novelty=2.,gamma=1.2,kappa=0.,step_size=.1,alpha=.5,hebb_eta=.035,rho=.95,decay=.0001,initial_weight=.05,max_weight=1.,ewc_lambda=100.,ewc_decay=.95,rbf_sigma=2.).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    a=p.parse_args(); torch.set_num_threads(a.threads); device=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); (out/'settings.json').write_text(json.dumps(vars(a),indent=2)); path=Path(a.data); path=path/'dataset.npz' if path.is_dir() else path; d=dict(np.load(path)); print('Device:',device,flush=True); rows=[]
    for seed in a.seeds:
        for name in a.models: rows.append(run(name,a,d,seed,device,out))
    with (out/'summary.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
