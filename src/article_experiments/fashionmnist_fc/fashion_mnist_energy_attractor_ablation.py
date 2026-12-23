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
        self.head=nn.Linear(32,getattr(a,"num_classes",10))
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

    # Fixed nested stratified pool; update count is independent of pool size.
    pool=None
    if a.hebb_data_fraction<1:
        yc=y.cpu(); gen=torch.Generator().manual_seed(seed+918273)
        parts=[]
        for c in range(a.num_classes):
            idx=(yc==c).nonzero().flatten(); idx=idx[torch.randperm(len(idx),generator=gen)]
            parts.append(idx[:max(1,int(len(idx)*a.hebb_data_fraction))])
        pool=torch.cat(parts).to(device)
    (out/'diagnostics.jsonl').write_text('')
    opt=torch.optim.Adam(model.parameters(),lr=a.lr); rows=[]; train_s=adapt_s=0.; best=-1.; best_state=None; minima_cache=None
    for epoch in range(1,a.epochs+1):
        if mode!='mlp' and epoch==a.warmup+1:
            start=time.perf_counter(); model.eval()
            model.update_banks(x[:a.init_samples],initialize=True); sync(device)
            adapt_s+=time.perf_counter()-start
        model.train(); sync(device); start=time.perf_counter(); correct=0; loss_sum=0.
        order=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch)).to(device)
        if a.num_classes<10:
            gen=torch.Generator().manual_seed(seed*100000+epoch+1234567)
            order=torch.cat([order]+[torch.randperm(len(y),generator=gen).to(device) for _ in range(math.ceil(a.presentation_count/len(y))-1)])[:a.presentation_count]
        for ids in order.split(a.batch_size):
            opt.zero_grad(set_to_none=True); logits=model(x[ids]); loss=F.cross_entropy(logits,y[ids]); loss.backward(); opt.step()
            correct+=int((logits.detach().argmax(-1)==y[ids]).sum()); loss_sum+=float(loss.detach())*len(ids)
        sync(device); train_s+=time.perf_counter()-start
        if mode=='hebbian' and model.energy_ready and epoch>=a.hebb_epoch and (epoch-a.hebb_epoch)%a.hebb_interval==0:
            start=time.perf_counter(); model.eval()
            ids=order[:min(a.hebb_samples,len(y))]
            if pool is not None:
                gen=torch.Generator().manual_seed(seed*100000+epoch+987654)
                ids=pool[torch.cat([torch.randperm(len(pool),generator=gen) for _ in range(math.ceil(a.hebb_samples/len(pool)))])[:a.hebb_samples].to(device)]
            model.update_banks(x[ids]); sync(device); adapt_s+=time.perf_counter()-start
        if model.energy_ready:
            diag=model.diagnostics(xv[:a.batch_size])
            if minima_cache is None or (mode=='hebbian' and epoch>=a.hebb_epoch and (epoch-a.hebb_epoch)%a.hebb_interval==0):
                minima_cache=[copy.deepcopy(b).cpu().count_minima() for b in model.banks]
            with (out/'diagnostics.jsonl').open('a') as f: f.write(json.dumps(dict(epoch=epoch,layers=diag))+'\n')
        va=accuracy(model,xv,yv,a.batch_size)
        if va>best:
            best=va; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict()); best_ready=model.energy_ready
        row=dict(epoch=epoch,train_online_acc=correct/len(order),val_acc=va,loss=loss_sum/len(order),active_centers=sum(int((b.weights>0).sum()) for b in model.banks if model.energy_ready),train_seconds=train_s,adapt_seconds=adapt_s)
        for i in range(2):
            row[f'centers_l{i+1}']=int((model.banks[i].weights>0).sum()) if model.energy_ready else 0
            row[f'minima_l{i+1}']=sum(minima_cache[i]) if model.energy_ready else 0
        row['hebb_pool_size']=len(pool) if pool is not None else len(y)
        rows.append(row); write_csv(out/'history.csv',rows)
        print(f'{mode:7s} seed={seed} epoch={epoch:3d}/{a.epochs} train={100*correct/len(order):5.2f}% val={100*va:5.2f}% '
              f'L1 C/M={row["centers_l1"]}/{row["minima_l1"]} L2 C/M={row["centers_l2"]}/{row["minima_l2"]} '
              f'time={train_s+adapt_s:.1f}s',flush=True)

    torch.save(model.state_dict(),out/'final.pt'); torch.save(best_state,out/'best_val.pt'); (out/'checkpoint_metadata.json').write_text(json.dumps(dict(final_energy_ready=model.energy_ready,best_energy_ready=best_ready)))
    return evaluate_best(a,seed,mode,data,device,out,best_state,best_ready,best_epoch,best,train_s,adapt_s)


def evaluate_best(a,seed,mode,data,device,out,best_state,best_ready,best_epoch,best,train_s,adapt_s):
    x,y,xv,yv,xt,yt=data
    model=Net(a,mode!='mlp').to(device)
    # Hebbian allocation changes buffer shapes; restore the checkpoint shapes first.
    for i,b in enumerate(model.banks):
        for name in ('centers','weights'):
            setattr(b,name,torch.empty_like(best_state[f'banks.{i}.{name}'],device=device))
    model.load_state_dict(best_state)
    model.energy_ready=best_ready
    model.eval()
    tr=accuracy(model,x,y,a.batch_size); va=accuracy(model,xv,yv,a.batch_size); te=accuracy(model,xt,yt,a.batch_size)
    if abs(va-best)>1e-6:
        raise RuntimeError(f'Restored validation accuracy {va} differs from saved {best}')
    batch=xt[:a.batch_size]; times=[]
    with torch.no_grad():
        for i in range(25):
            sync(device); t=time.perf_counter(); model(batch); sync(device)
            if i>=5: times.append(time.perf_counter()-t)
    minima=[v for b in model.banks for v in copy.deepcopy(b).cpu().count_minima()] if best_ready else []
    result=dict(seed=seed,mode=mode,train_acc=tr,val_acc=va,test_acc=te,best_val_acc=best,best_val_epoch=best_epoch,train_seconds=train_s,adapt_seconds=adapt_s,total_training_seconds=train_s+adapt_s,inference_ms_per_sample=1000*float(np.median(times))/len(batch),active_centers=sum(int((b.weights>0).sum()) for b in model.banks) if best_ready else 0,detected_minima=sum(minima),minima_per_neuron_mean=float(np.mean(minima)) if minima else 0.,trainable_params=sum(p.numel() for p in model.parameters()),storage_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),evaluation_checkpoint="best_val",energy_ready=best_ready)
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(f'BEST VAL epoch={best_epoch} {mode} seed={seed} test={100*te:.2f}% centers={result["active_centers"]} minima={sum(minima)} time={train_s+adapt_s:.1f}s',flush=True); return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reevaluate',type=int,choices=[0,1],default=0)
    p.add_argument('--hebb-data-fraction',type=float,default=1.)
    p.add_argument('--num-classes',type=int,default=10)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--sweep',choices=['none','fraction','classes','both'],default='none')
    for name,value in dict(epochs=50,warmup=5,batch_size=128,wells=4,max_basis=16,steps=8,hebb_epoch=10,hebb_interval=5,hebb_passes=1,hebb_samples=1000,init_samples=1024,threads=1,train_limit=0).items(): p.add_argument('--'+name.replace('_','-'),type=int,default=value)
    for name,value in dict(alpha=.25,lr=.001,strength=1.,sigma_ratio=.30,step_size=.20,gamma=.3,hebb_eta=.00005,rho=.95,novelty=4.,decay=.0001,max_weight=100.,initial_weight=.001).items(): p.add_argument('--'+name.replace('_','-'),type=float,default=value)
    p.add_argument('--seeds',default='0,1,2'); p.add_argument('--models',default='mlp,fixed,hebbian'); p.add_argument('--device',default='auto',choices=['auto','cpu','cuda','mps']); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/fashion_energy_pilot'); a=p.parse_args()
    if a.reevaluate:
        saved=json.loads((Path(a.out)/'config.json').read_text())
        saved.update(out=a.out,reevaluate=1,workers=1,sweep='none',device=a.device)
        a=argparse.Namespace(**saved)
    if not 0<=a.warmup<a.epochs or a.gamma<=0 or a.strength<=0: p.error('Require 0 <= warmup < epochs and positive gamma/strength')
    if a.wells<2 or a.max_basis<a.wells or a.hebb_interval<1 or a.init_samples<a.wells: p.error('Invalid bank configuration')
    if not 0<a.hebb_data_fraction<=1 or not 2<=a.num_classes<=10 or a.workers<1: p.error('Invalid fraction, class count or workers')
    if a.workers>1 or a.sweep!='none':
        launch(a); return
    torch.set_num_threads(a.threads); device=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    from torchvision.datasets import FashionMNIST
    train=FashionMNIST(a.data,train=True,download=True); test=FashionMNIST(a.data,train=False,download=True)
    xx=train.data.flatten(1).float()/255.; yy=train.targets; xt=test.data.flatten(1).float()/255.; yt=test.targets
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    if not a.reevaluate: (root/'config.json').write_text(json.dumps(vars(a),indent=2))
    results=[]
    for seed in map(int,a.seeds.split(',')):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        order=torch.randperm(len(yy),generator=torch.Generator().manual_seed(seed)); ti,vi=order[:50000],order[50000:]
        if a.train_limit: ti=ti[:a.train_limit]
        a.presentation_count=len(ti)
        classes=torch.randperm(10,generator=torch.Generator().manual_seed(seed+73421))[:a.num_classes].sort().values if a.num_classes<10 else torch.arange(10)
        mapping=torch.full((10,),-1,dtype=torch.long); mapping[classes]=torch.arange(len(classes))
        ti=ti[mapping[yy[ti]]>=0]; vi=vi[mapping[yy[vi]]>=0]; test_mask=mapping[yt]>=0
        seed_dir=root/f'seed_{seed}'; seed_dir.mkdir(exist_ok=True)
        (seed_dir/'classes.json').write_text(json.dumps(classes.tolist()))
        x=xx[ti]; mean=x.mean(); std=x.std().clamp_min(1e-6)
        data=tuple(t.to(device) for t in ((x-mean)/std,mapping[yy[ti]],(xx[vi]-mean)/std,mapping[yy[vi]],(xt[test_mask]-mean)/std,mapping[yt[test_mask]]))
        base=Net(a,False); initial=copy.deepcopy(base.state_dict()); bank_state=None
        for mode in a.models.split(','):
            if mode not in ('mlp','fixed','hebbian'): p.error('Unknown model '+mode)
            if a.reevaluate:
                out=root/f'seed_{seed}'/mode
                if not all((out/name).is_file() for name in ('metrics.json','best_val.pt','checkpoint_metadata.json')): continue
                old=json.loads((out/'metrics.json').read_text())
                meta=json.loads((out/'checkpoint_metadata.json').read_text())
                state=torch.load(out/'best_val.pt',map_location=device,weights_only=True)
                backup=out/'metrics_final_original.json'
                if not backup.exists() and old.get('evaluation_checkpoint')!='best_val': backup.write_text(json.dumps(old,indent=2))
                results.append(evaluate_best(a,seed,mode,data,device,out,state,meta['best_energy_ready'],old['best_val_epoch'],old['best_val_acc'],old['train_seconds'],old['adapt_seconds']))
            else:
                results.append(run(a,seed,mode,data,device,initial,bank_state))
            if results: write_csv(root/'summary.csv',results)
    for mode in a.models.split(','):
        vals=[100*r['test_acc'] for r in results if r['mode']==mode]
        if not vals: continue
        sd=f'{np.std(vals,ddof=1):.2f}' if len(vals)>1 else 'N/A'
        print(f'{mode}: {np.mean(vals):.2f} +/- {sd}% (n={len(vals)})',flush=True)
def launch(a):
    import subprocess, sys, os
    from concurrent.futures import ThreadPoolExecutor
    from torchvision.datasets import FashionMNIST
    # Download once before spawning independent processes.
    FashionMNIST(a.data,train=True,download=True); FashionMNIST(a.data,train=False,download=True)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    configs=[]
    if a.sweep in ('fraction','both'): configs.extend((root/'fraction'/f'fraction_{f}',f,10) for f in (.1,.2,.4,.8))
    if a.sweep in ('classes','both'): configs.extend((root/'classes'/f'classes_{k}',1.,k) for k in (2,4,6,8))
    if a.sweep=='none': configs=[(root,a.hebb_data_fraction,a.num_classes)]
    jobs=[(folder,f,k,int(seed)) for folder,f,k in configs for seed in a.seeds.split(',')]
    def job(item):
        folder,f,k,seed=item
        work=folder/'workers'/f'seed_{seed}'; work.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,'-u',str(Path(__file__).resolve())]
        opts=vars(a).copy(); opts.update(workers=1,sweep='none',out=str(work),seeds=str(seed),hebb_data_fraction=f,num_classes=k)
        for key,val in opts.items(): args.extend(['--'+key.replace('_','-'),str(val)])
        env=os.environ.copy()
        for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): env[key]=str(a.threads)
        print(f'START fraction={f} classes={k} seed={seed}',flush=True)
        with (work/'run.log').open('w') as log:
            proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
            for line in proc.stdout:
                log.write(line); log.flush(); print(f'[f={f} k={k}] {line}',end='',flush=True)
            if proc.wait(): raise RuntimeError(f'Failed: {work}/run.log')
        return folder,work
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        completed=list(executor.map(job,jobs))
    for folder,_,_ in configs:
        rows=[]
        for dest,work in completed:
            if dest==folder:
                with (work/'summary.csv').open() as file: rows.extend(csv.DictReader(file))
        write_csv(folder/'summary.csv',rows)
        print(f'COMPLETE {folder}: {len(rows)} runs',flush=True)

if __name__=='__main__': main()
