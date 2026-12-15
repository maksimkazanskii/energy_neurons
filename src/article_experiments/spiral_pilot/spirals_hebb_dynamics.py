#!/usr/bin/env python3
"""E3: paired fixed/Hebbian branches, reusing E1 warmup checkpoints."""
import argparse, copy, csv, json, statistics, subprocess, sys, os
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from spirals_multidimensional import Net, make_spirals, seed_all, acc
import torch.nn.functional as F


def settings(eta):
    return SimpleNamespace(alpha=.5, strength=.2, sigma_ratio=.2, steps=8,
        step_size=.04, batch_size=64, lr=.001, hebb_passes=1, hebb_eta=eta,
        rho=.95, max_basis=32, novelty=2., decay=.0001, max_weight=.1,
        initial_weight=.001)

@torch.no_grad()
def diagnostics(model, reference, probes):
    # Same frozen epoch-300 cues for both landscapes, per layer.
    result=[]
    for b,r,u in zip(model.banks,reference.banks,probes):
        g=b.grad(u); g0=r.grad(u)
        result.append((float((g-g0).norm()/(g0.norm()+1e-12)),
                       float(np.mean(b.count_minima()))))
    return result

@torch.no_grad()
def plot_landscapes(models, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(models),2,figsize=(7,2.7*len(models)),squeeze=False)
    for layer in range(2):
        banks=[m.banks[layer] for _,m in models]; ref=banks[0]
        # Same plane for all branches: first two coordinates through reference center.
        origin=ref.centers[0,0].clone(); s=ref.sigma[0,0]
        c=torch.cat([b.centers[0,b.weights[0]>0,:2] for b in banks]); lo=c.min(0).values-2*s; hi=c.max(0).values+2*s
        xx,yy=torch.meshgrid(torch.linspace(lo[0],hi[0],100),torch.linspace(lo[1],hi[1],100),indexing='xy')
        z=origin.repeat(10000,1); z[:,:2]=torch.stack([xx.ravel(),yy.ravel()],-1)
        es=[(-(b.weights[0]*torch.exp(-.5*((z[:,None]-b.centers[0])/b.sigma[0,0]).square().sum(-1))).sum(-1)).reshape(100,100).numpy() for b in banks]
        levels=np.linspace(min(e.min() for e in es),max(e.max() for e in es)+1e-12,30)
        for i,((label,_),e) in enumerate(zip(models,es)):
            ax=axes[i,layer]; im=ax.contourf(xx,yy,e,levels=levels); ax.set_title(f'{label}: L{layer+1}, neuron 1'); ax.set_aspect('equal'); fig.colorbar(im,ax=ax)
    fig.tight_layout(); fig.savefig(out/'landscapes.pdf'); plt.close(fig)


def worker(args,seed):
    torch.set_num_threads(1); seed_all(seed)
    out=args.out/f'seed_{seed}'; out.mkdir(parents=True,exist_ok=True)
    x,y=make_spirals(seed=seed+100); xt,yt=make_spirals(seed=seed+200)
    ck=args.e1/f'seed_{seed}'/f'w8_fixed_m8_seed{seed}'/'warmup.pt'
    checkpoint=torch.load(ck,map_location='cpu',weights_only=True)
    if checkpoint['epoch']!=300: raise ValueError(f'Expected epoch 300: {ck}')
    ref=Net(8,8,settings(0),'fixed'); ref.load_state_dict(checkpoint['model']); ref.eval()
    with torch.no_grad(): probes=[ref.vectors(xt),ref.vectors(ref.layer(xt,0))]
    rows=[]; histories=[]; snapshots=[]
    for eta in args.etas:
        a=settings(eta); model=copy.deepcopy(ref); model.a=a; opt=torch.optim.Adam(model.parameters(),lr=a.lr); opt.load_state_dict(copy.deepcopy(checkpoint['optimizer'])); torch.set_rng_state(checkpoint['rng'].clone())
        label='fixed' if eta==0 else f'hebb_eta_{eta:g}'
        for ep in range(301,args.epochs+1):
            if (ep-301)%25==0:
                model.eval(); before=acc(model,xt,yt); prior=copy.deepcopy(model)
                if eta>0: model.adapt(x)
                after=acc(model,xt,yt); cumulative=diagnostics(model,ref,probes); immediate=diagnostics(model,prior,probes)
                row=dict(seed=seed,eta=eta,epoch=ep-1,accuracy_before=100*before,accuracy_after=100*after,delta_accuracy_pp=100*(after-before))
                for i,((df,n),(di,_)) in enumerate(zip(cumulative,immediate),1): row.update({f'gradient_change_L{i}':df,f'immediate_gradient_change_L{i}':di,f'minima_L{i}':n})
                rows.append(row); print(row,flush=True)
                if ep==301: snapshots.append((label,copy.deepcopy(model)))
            model.train()
            for ix in torch.randperm(len(y)).split(a.batch_size):
                opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x[ix]),y[ix]); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
            if ep%10==0 or ep==args.epochs: histories.append(dict(seed=seed,eta=eta,epoch=ep,test_accuracy=100*acc(model,xt,yt)))
        torch.save(model.state_dict(),out/f'{label}.pt')
        for name,data in [('events.csv',rows),('history.csv',histories)]:
            with (out/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    if args.plots: plot_landscapes(snapshots,out)


def aggregate(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[r for p in sorted(out.glob('seed_*/events.csv')) for r in csv.DictReader(p.open())]; hist=[r for p in sorted(out.glob('seed_*/history.csv')) for r in csv.DictReader(p.open())]
    if not rows: raise SystemExit('No events found')
    metrics=['gradient_change_L1','gradient_change_L2','minima_L1','minima_L2','delta_accuracy_pp']; summary=[]
    for eta in sorted({float(r['eta']) for r in rows}):
        for ep in sorted({int(r['epoch']) for r in rows}):
            rs=[r for r in rows if float(r['eta'])==eta and int(r['epoch'])==ep]
            if not rs: continue
            item=dict(eta=eta,epoch=ep,seeds=len(rs))
            for k in metrics:
                v=[float(r[k]) for r in rs]; item[k+'_mean']=statistics.mean(v); item[k+'_sd']=statistics.stdev(v) if len(v)>1 else float('nan')
            summary.append(item)
    with (out/'comparison.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7)); colors=['steelblue','darkorange','seagreen','purple']
    for j,eta in enumerate(sorted({r['eta'] for r in summary})):
        rs=[r for r in summary if r['eta']==eta]; label='Fixed' if eta==0 else f'Hebbian {eta:g}'; color=colors[j%len(colors)]
        for ax,keys in zip(axes,[metrics[:2],metrics[2:4],metrics[4:]]):
            for i,k in enumerate(keys):
                t=[r['epoch'] for r in rs]; v=np.array([r[k+'_mean'] for r in rs]); sd=np.array([r[k+'_sd'] for r in rs]); ax.plot(t,v,color=color,ls='-' if i==0 else '--',label=label if len(keys)==1 else f'{label} L{i+1}'); ax.fill_between(t,v-sd,v+sd,color=color,alpha=.08)
    for ax,title in zip(axes,['Gradient change vs epoch 300','Detected minima per neuron','Immediate accuracy change (pp)']): ax.set_title(title); ax.set_xlabel('Epoch'); ax.grid(alpha=.2); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out/'dynamics.pdf'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for j,eta in enumerate(sorted({float(r['eta']) for r in hist})):
        t=sorted({int(r['epoch']) for r in hist if float(r['eta'])==eta}); vs=[[float(r['test_accuracy']) for r in hist if float(r['eta'])==eta and int(r['epoch'])==ep] for ep in t]; mu=np.array([np.mean(v) for v in vs]); sd=np.array([np.std(v,ddof=1) if len(v)>1 else np.nan for v in vs]); color=colors[j%len(colors)]; ax.plot(t,mu,color=color,label='Fixed' if eta==0 else f'Hebbian {eta:g}'); ax.fill_between(t,mu-sd,mu+sd,color=color,alpha=.12)
    ax.set(xlabel='Epoch',ylabel='Test accuracy (%)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'accuracy.pdf'); plt.close(fig)
    print(f'Wrote statistics and figures to {out}')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--e1',type=Path,default=Path('results/spirals_multidimensional_5seeds')); p.add_argument('--out',type=Path,default=Path('results/spirals_hebb_dynamics')); p.add_argument('--seeds',default='0,1,2,3,4'); p.add_argument('--etas',default='0,0.0001,0.001,0.01'); p.add_argument('--epochs',type=int,default=500); p.add_argument('--plots',action='store_true'); p.add_argument('--stats-only',action='store_true'); p.add_argument('--worker',type=int); a=p.parse_args(); a.etas=list(map(float,a.etas.split(','))); a.out.mkdir(parents=True,exist_ok=True)
    if a.stats_only: aggregate(a.out); return
    if a.worker is not None: worker(a,a.worker); return
    seeds=list(map(int,a.seeds.split(','))); env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for s in seeds:
        ck=a.e1/f'seed_{s}'/f'w8_fixed_m8_seed{s}'/'warmup.pt'
        if not ck.is_file(): p.error(f'Missing checkpoint: {ck}')
    procs=[subprocess.Popen([sys.executable,'-u',__file__,*sys.argv[1:],'--worker',str(s)],env=env) for s in seeds]
    codes=[proc.wait() for proc in procs]
    if any(codes): raise SystemExit(f'Worker failure: {codes}')
    aggregate(a.out)
if __name__=='__main__': main()
