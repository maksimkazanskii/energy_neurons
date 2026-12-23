#!/usr/bin/env python3
"""Replay-free associative retrieval on frozen embeddings; CPU, float64."""
import argparse, csv, math
from pathlib import Path
import torch
import torch.nn.functional as F

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k,v in dict(memories=50,group_size=5,presentations=1600,queries=20,max_basis=256,steps=100,threads=1).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
 for k,v in dict(noise=.06,sigma=.6,novelty=2.,kappa=0.,gamma=1.2,eta=.035,rho=.95,max_weight=100.,tol=1e-7).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
 p.add_argument('--cache',default='data/cifar100_embeddings'); p.add_argument('--out',default='results/cifar100_single_neuron_memory'); p.add_argument('--seeds',default='0'); p.add_argument('--models',default='fixed,hebbian'); p.add_argument('--synthetic-dim',type=int,default=0); a=p.parse_args()
 torch.set_num_threads(a.threads); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
 assert a.memories%a.group_size==0 and a.max_basis>=a.group_size and a.sigma>0 and a.noise>=0 and a.kappa>=0 and a.gamma>0 and a.presentations>0 and a.queries>0
 if not a.synthetic_dim: x=torch.load(Path(a.cache)/'resnet50.pt',map_location='cpu',weights_only=True)['train'][0]
 rows=[]
 for seed in map(int,a.seeds.split(',')):
  g=torch.Generator().manual_seed(seed)
  raw=torch.randn(a.memories,a.synthetic_dim,generator=g,dtype=torch.float64) if a.synthetic_dim else x[torch.randperm(len(x),generator=g)[:a.memories]].double()
  # Unit sphere: noise is RMS Euclidean perturbation, not per-coordinate SD.
  targets=F.normalize(raw,dim=-1); d=targets.shape[1]; s=a.sigma; noise=a.noise
  def perturb(t,gen): return t+torch.randn(t.shape,generator=gen,dtype=t.dtype)*noise/math.sqrt(d)
  for mode in a.models.split(','):
   assert mode in ('fixed','hebbian')
   train=torch.Generator().manual_seed(seed+10000); c=targets[:a.group_size].clone(); w=torch.ones(len(c),dtype=torch.float64)*s*s
   def q(z): return (z.square().sum(-1,keepdim=True)+c.square().sum(-1)-2*z@c.T).clamp_min(0)/s**2
   def relax(u,gamma):
    z=u.clone()
    for _ in range(a.steps):
     f=torch.exp(-q(z)/2)*w/s**2; den=f.sum(-1,keepdim=True)+a.kappa+gamma
     new=torch.where(den>1e-30,(f@c+gamma*u)/den.clamp_min(1e-30),z)
     if (new-z).norm(dim=-1).max()<a.tol: return new
     z=new
    return z
   # Same noisy presentation sequence for both models; no past-group updates.
   for end in range(a.group_size,a.memories+1,a.group_size):
    group=targets[end-a.group_size:end]
    for idx in torch.randperm(a.group_size*a.presentations,generator=train)%a.group_size:
     u=perturb(group[int(idx):int(idx)+1],train)
     if mode=='fixed': continue
     if len(c)<a.max_basis and q(u).min().sqrt()*s>max(a.novelty*noise,1e-8):
      c=torch.cat((c,u)); w=torch.cat((w,torch.tensor([s*s],dtype=w.dtype)))
     z=relax(u,a.gamma); pre=torch.exp(-q(u)[0]/2); post=torch.exp(-q(z)[0]/2)
     w=(w+a.eta*s*s*pre*((1-a.rho)*post+a.rho*pre)).clamp(max=a.max_weight*s*s)
    # Evaluation only: target identities are never used in adaptive updates.
    seen=targets[:end]; starts=torch.cat((c,seen)); zz=relax(starts,0.)
    minima=[]
    for v in zz:
     delta=v-c; f=w*torch.exp(-delta.square().sum(-1)/(2*s*s)); grad=a.kappa*v+(f[:,None]*delta).sum(0)/s**2
     if grad.norm()>1e-6 or any((v-r).norm()<1e-4 for r in minima): continue
     A=f.sqrt()[:,None]*delta; eig=a.kappa+f.sum()/s**2-torch.linalg.eigvalsh(A@A.T)[-1]/s**4
     if eig>1e-8: minima.append(v)
    eg=torch.Generator().manual_seed(seed+20000+end); cues=perturb(seen.repeat_interleave(a.queries,0),eg); ret=relax(relax(cues,a.gamma),0.)
    truth=torch.arange(end).repeat_interleave(a.queries); nearest=torch.cdist(ret,seen).argmin(1); correct=nearest==truth
    if minima:
     m=torch.stack(minima); dist,ids=torch.cdist(ret,m).min(1); valid=dist<1e-3; owners=torch.cdist(m,seen).argmin(1); success=correct & valid & (owners[ids]==truth)
     exclusive=sum(bool((success & (truth==i)).any()) and len(torch.unique(ids[success & (truth==i)]))==1 for i in range(end))
    else: success=torch.zeros_like(correct); exclusive=0
    old=truth<end-a.group_size
    row=dict(seed=seed,model=mode,seen=end,centers=len(c),minima=len(minima),nearest_accuracy=float(correct.double().mean()),stable_retrieval=float(success.double().mean()),old_retrieval=float(success[old].double().mean()) if old.any() else '',exclusive_targets=exclusive)
    rows.append(row); print(row,flush=True)
    with (root/'history.csv').open('w',newline='') as f:
     writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
   torch.save(dict(centers=c,weights=w,targets=targets,sigma=s),root/f'{mode}_seed{seed}.pt')
if __name__=='__main__': main()
