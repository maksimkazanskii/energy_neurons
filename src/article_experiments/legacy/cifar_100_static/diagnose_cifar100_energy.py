#!/usr/bin/env python3
import argparse,json,copy
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import numpy as np
from cifar100_full_energy_optimized import CNN,seed,save_csv

@torch.no_grad()
def probe(model,x,ratio,gen,npatch):
    rows=[]
    for i,bank in enumerate(model.banks):
        if i<4:
            p=F.unfold(x,3,padding=1).transpose(1,2)
            ids=torch.randint(p.shape[1],(len(x),npatch),generator=gen).to(x.device)
            u=p[torch.arange(len(x),device=x.device)[:,None],ids].reshape(-1,p.shape[-1]); layer=model.convs[i]; w=layer.weight.flatten(1)
        else:
            u=x.mean((2,3)); w=model.projection.weight
        c=bank.centers; s=bank.sigma; active=bank.weights>0
        dist=torch.cdist(u[None].expand(len(c),-1,-1),c).masked_fill(~active[:,None,:],float('inf'))
        near=dist.min(-1).values/s
        z=bank.relax(u); delta=z-u[None]; base=F.linear(u,w).T; dy=model.a.alpha*(delta*w[:,None,:]).sum(-1)
        dt=(1/(model.a.gamma+bank.weights.sum(-1)/s[:,0].square())).clamp(max=model.a.dt)
        rows.append(dict(sigma_multiplier=ratio,layer=i+1,input_dim=u.shape[-1],cues=len(u),sigma_mean=float(s.mean()),dt_mean=float(dt.mean()),dt_min=float(dt.min()),nearest_sigma_median=float(near.median()),coverage_1sigma_pct=float((near<=1).float().mean()*100),coverage_2sigma_pct=float((near<=2).float().mean()*100),max_gaussian_mean=float(torch.exp(-.5*near.square()).mean()),relax_pct=float(100*delta.norm(dim=-1).mean()/u.norm(dim=-1).mean().clamp_min(1e-12)),mixed_pct=float(100*model.a.alpha*delta.norm(dim=-1).mean()/u.norm(dim=-1).mean().clamp_min(1e-12)),projection_pct=float(100*dy.square().mean().sqrt()/base.square().mean().sqrt().clamp_min(1e-12))))
        if i<4: x=model.block(x,i)
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--checkpoint'); p.add_argument('--size',default='tiny'); p.add_argument('--wells',type=int,default=4); p.add_argument('--seed',type=int,default=0); p.add_argument('--device',default='cpu'); p.add_argument('--images',type=int,default=16); p.add_argument('--patches',type=int,default=8); p.add_argument('--multipliers',default='1,2,4,8'); p.add_argument('--smoke',action='store_true'); p.add_argument('--out',default='diagnostics.csv'); args=p.parse_args()
    root=Path(args.root); a=SimpleNamespace(**json.loads((root/'config.json').read_text())); d=torch.device(args.device); torch.set_num_threads(4); seed(args.seed); model=CNN(args.size,args.wells,a).to(d).eval()
    if args.smoke:
        x=torch.randn(args.images,3,32,32); plain=torch.utils.data.TensorDataset(torch.randn(32,3,32,32),torch.zeros(32,dtype=torch.long)); loader=torch.utils.data.DataLoader(plain,batch_size=8); model.update_banks(loader,d,32,True)
    else:
        from torchvision import datasets,transforms
        ds=datasets.CIFAR100(a.data,train=True,download=False,transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.5071,.4867,.4408),(.2675,.2565,.2761))])); split=np.load(root/f'split_seed{args.seed}.npz'); ids=split['val'][:args.images]; x=torch.stack([ds[int(j)][0] for j in ids]); ck=Path(args.checkpoint) if args.checkpoint else root/f'{args.size}_fixed_m{args.wells}_seed{args.seed}'/'warmup.pt'
        if not ck.exists(): raise SystemExit(f'Checkpoint not ready: {ck}. Wait for the fixed warmup epoch.')
        state=torch.load(ck,map_location='cpu',weights_only=True); state=state.get('model',state)
        for i,b in enumerate(model.banks):
            for name in ('centers','weights','sigma'): setattr(b,name,torch.empty_like(state[f'banks.{i}.{name}'],device=d))
        model.load_state_dict(state)
    x=x.to(d); rows=[]
    for ratio in map(float,args.multipliers.split(',')):
        if ratio<=0: raise ValueError('Bandwidth multipliers must be positive')
        m=copy.deepcopy(model)
        for b in m.banks: b.sigma.mul_(ratio)
        rr=probe(m,x,ratio,torch.Generator().manual_seed(7919),args.patches); rows.extend(rr)
        for r in rr: print(f"sigma x{ratio:g} L{r['layer']} d={r['input_dim']} nearest={r['nearest_sigma_median']:.3f} sigma coverage2={r['coverage_2sigma_pct']:.2f}% dt={r['dt_mean']:.5g} relax={r['relax_pct']:.5f}% projection={r['projection_pct']:.5f}%",flush=True)
    save_csv(Path(args.out),rows); print('Saved',args.out)
if __name__=='__main__': main()
