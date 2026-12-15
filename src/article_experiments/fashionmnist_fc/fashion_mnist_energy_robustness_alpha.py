#!/usr/bin/env python3
import argparse, csv, json, importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import numpy as np

LEVELS={'gaussian':[0,.05,.1,.2,.3,.5], 'salt_pepper':[0,.05,.1,.2,.3,.4], 'masking':[0,.1,.2,.3,.5,.7], 'fgsm':[0,.01,.03,.05,.1,.2], 'pgd':[0,.01,.03,.05,.1,.2]}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--source',default='fashion_mnist_energy.py'); p.add_argument('--out',default='results/fashion_robustness'); p.add_argument('--data',default='data'); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--threads',type=int,default=1); p.add_argument('--device',default='cpu',choices=['cpu','cuda','mps']); p.add_argument('--seeds',default='0,1,2,3,4'); p.add_argument('--checkpoint',choices=['best_val','final'],default='best_val'); p.add_argument('--methods',default=','.join(LEVELS)); p.add_argument('--pgd-steps',type=int,default=20); p.add_argument('--pgd-restarts',type=int,default=3); p.add_argument('--limit',type=int,default=0); p.add_argument('--alpha',type=float,default=None); a=p.parse_args()
    if a.alpha is not None and not 0 <= a.alpha <= 1: p.error('alpha must be in [0,1]')
    torch.set_num_threads(a.threads); device=torch.device(a.device)
    spec=importlib.util.spec_from_file_location('energy_source',a.source); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    from torchvision.datasets import FashionMNIST
    train=FashionMNIST(a.data,train=True,download=True); test=FashionMNIST(a.data,train=False,download=True)
    root=Path(a.root); cfg=SimpleNamespace(**json.loads((root/'config.json').read_text())); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    training_alpha=cfg.alpha
    if a.alpha is not None: cfg.alpha=a.alpha
    (out/'evaluation_config.json').write_text(json.dumps(dict(vars(a),training_alpha=training_alpha,inference_alpha=cfg.alpha),indent=2))
    rows=[]; methods=a.methods.split(','); assert all(m in LEVELS for m in methods)
    xt=test.data.flatten(1); yt=test.targets; n=a.limit or len(yt); n=min(n,len(yt))
    for seed in map(int,a.seeds.split(',')):
        ids=torch.randperm(len(train.targets),generator=torch.Generator().manual_seed(seed))[:50000]
        if cfg.train_limit: ids=ids[:cfg.train_limit]
        x=train.data[ids].flatten(1).float()/255.; mean=x.mean().item(); std=x.std().clamp_min(1e-6).item(); del x
        for mode in ('mlp','fixed','hebbian'):
            folder=root/f'seed_{seed}'/mode; state=torch.load(folder/(a.checkpoint+'.pt'),map_location='cpu',weights_only=True)
            model=mod.Net(cfg,mode!='mlp'); meta=json.loads((folder/'checkpoint_metadata.json').read_text())
            model.energy_ready=meta['best_energy_ready' if a.checkpoint=='best_val' else 'final_energy_ready']
            for i,b in enumerate(model.banks):
                for name in ('centers','weights','sigma','step_cap'): setattr(b,name,torch.empty_like(state[f'banks.{i}.{name}']))
            model.load_state_dict(state,strict=True); del state; model.to(device).eval(); model.requires_grad_(False)
            def logits(z): return model((z-mean)/std)
            for method in methods:
                for severity in LEVELS[method]:
                    correct=clean_correct=retained=0
                    for start in range(0,n,a.batch_size):
                        x=xt[start:min(start+a.batch_size,n)].to(device).float()/255.; y=yt[start:min(start+a.batch_size,n)].to(device)
                        g=torch.Generator().manual_seed(1729+seed*1000003+start)
                        def rand(): return torch.rand(x.shape,generator=g).to(device)
                        with torch.no_grad(): clean=logits(x).argmax(1).eq(y)
                        if severity==0: good=clean
                        elif method in ('fgsm','pgd'):
                            good=clean.clone()
                            for restart in range(1 if method=='fgsm' else a.pgd_restarts):
                                z=x.clone() if method=='fgsm' else (x+(2*rand()-1)*severity).clamp(0,1)
                                for _ in range(1 if method=='fgsm' else a.pgd_steps):
                                    z=z.detach().requires_grad_(True); loss=F.cross_entropy(logits(z),y); grad=torch.autograd.grad(loss,z)[0]
                                    with torch.no_grad():
                                        z=z+(severity if method=='fgsm' else 2.5*severity/a.pgd_steps)*grad.sign(); z=torch.maximum(torch.minimum(z,x+severity),x-severity).clamp(0,1)
                                        good &= logits(z).argmax(1).eq(y)
                        else:
                            with torch.no_grad():
                                if method=='gaussian': z=(x+severity*torch.randn(x.shape,generator=g).to(device)).clamp(0,1)
                                elif method=='masking': z=x.masked_fill(rand()<severity,0)
                                else:
                                    r=rand(); z=torch.where(r<severity/2,0.,torch.where(r<severity,1.,x))
                                good=logits(z).argmax(1).eq(y)
                        correct+=int(good.sum()); clean_correct+=int(clean.sum()); retained+=int((good&clean).sum())
                    row=dict(seed=seed,model=mode,method=method,severity=severity,n=n,accuracy=correct/n,clean_accuracy=clean_correct/n,accuracy_drop=(clean_correct-correct)/n,clean_correct_retention=retained/max(1,clean_correct)); rows.append(row)
                    with (out/'per_seed.csv').open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(rows)
                    print(f'{seed} {mode} {method} {severity:g}: {correct/n:.4f}',flush=True)
            del model
    summary=[]
    for mode in ('mlp','fixed','hebbian'):
        for method in methods:
            for severity in LEVELS[method]:
                rr=[r for r in rows if r['model']==mode and r['method']==method and r['severity']==severity]; v=[r['accuracy'] for r in rr]; d=[r['accuracy_drop'] for r in rr]; summary.append(dict(model=mode,method=method,severity=severity,seeds=len(v),accuracy_mean=np.mean(v),accuracy_std=np.std(v,ddof=1) if len(v)>1 else float('nan'),drop_mean=np.mean(d)))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
if __name__=='__main__': main()
