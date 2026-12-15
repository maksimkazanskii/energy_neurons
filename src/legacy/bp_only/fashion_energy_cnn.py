 #!/usr/bin/env python3
"""FashionMNIST matched CNNs; fixed channel-wise energy activations, BP only."""
import argparse, csv, json, time, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Energy(nn.Module):
    def __init__(self,c,m,a):
        super().__init__(); self.m=m; self.a=a
        centers=torch.linspace(-.8,.8,m).repeat(c,1)
        sigma=torch.full((c,1),1.6/(m-1)*.2)
        self.register_buffer('centers',centers); self.register_buffer('sigma',sigma)
        self.register_buffer('weights',torch.full((c,m),a.strength/m))
        self.register_buffer('step', (1/(a.gamma+self.weights.sum(-1)/sigma[:,0].square())).clamp(max=a.dt))
        # All channels share the same fixed landscape; verify autonomous minima.
        grid=torch.linspace(-1,1,32769)[:,None].expand(-1,c)
        g=self.grad(grid); counts=((g[:-1]<0)&(g[1:]>=0)).sum(0)
        if not (counts==m).all(): raise RuntimeError(f'Minima verification failed: {counts}')
        self.count=int(counts[0])
        if a.engine=='lookup':
            grid=torch.linspace(-1,1,a.grid_size)[:,None].expand(-1,c)
            with torch.no_grad(): self.register_buffer('lut',self.relax(grid).T.contiguous())
    def grad(self,z):
        q=(z[...,None]-self.centers)/self.sigma
        return (self.weights*torch.exp(-.5*q.square())*q/self.sigma).sum(-1)
    def relax(self,u):
        z=u
        for _ in range(self.a.steps): z=z-self.step*(self.grad(z)+self.a.gamma*(z-u))
        return (1-self.a.alpha)*u+self.a.alpha*z
    def forward(self,u):
        x=u.movedim(1,-1)
        if self.a.engine=='exact': return self.relax(x).movedim(-1,1)
        t=(x.clamp(-1,1)+1)*(.5*(self.a.grid_size-1)); i=t.floor().long().clamp(0,self.a.grid_size-2); f=t-i
        c=torch.arange(x.shape[-1],device=x.device)
        y=self.lut[c,i]*(1-f)+self.lut[c,i+1]*f
        return y.movedim(-1,1)

class CNN(nn.Module):
    def __init__(self,w,m,a):
        super().__init__(); self.a=a; self.m=m
        self.convs=nn.ModuleList([nn.Conv2d(1,w,3,padding=1),nn.Conv2d(w,2*w,3,padding=1)])
        self.norms=nn.ModuleList([nn.GroupNorm(1,w),nn.GroupNorm(1,2*w)])
        self.head=nn.Linear(2*w*7*7,10)
        self.energies=nn.ModuleList([Energy(c,m,a) for c in (w,2*w)]) if m else nn.ModuleList()
    def forward(self,x):
        for i,(conv,norm) in enumerate(zip(self.convs,self.norms)):
            x=F.avg_pool2d(norm(conv(x)),2); x=F.relu(x) if self.a.baseline=='relu' and not self.m else torch.tanh(.6*x)
            if self.m: x=self.energies[i](x)
        return self.head(x.flatten(1))

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize()
    elif device.type=='mps': torch.mps.synchronize()
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
def evaluate(model,loader,d):
    model.eval(); correct=total=0
    with torch.inference_mode():
        for x,y in loader:
            x,y=x.to(d),y.to(d); correct+=(model(x).argmax(1)==y).sum().item(); total+=len(y)
    return correct/total

def run(a,w,m,s,train,val,test,d,root):
    seed_all(s); model=CNN(w,m,a).to(d); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    loader=torch.utils.data.DataLoader(train,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(s),num_workers=0)
    name=f'w{w}_'+(f'en{m}' if m else a.baseline)+f'_seed{s}'; out=root/name; out.mkdir(exist_ok=True)
    rows=[]; best=-1.; elapsed=0
    for ep in range(1,a.epochs+1):
        model.train(); sync(d); start=time.perf_counter(); correct=total=0; losses=0.
        for x,y in loader:
            x,y=x.to(d),y.to(d); opt.zero_grad(set_to_none=True); pred=model(x); loss=F.cross_entropy(pred,y); loss.backward(); opt.step()
            correct+=(pred.detach().argmax(1)==y).sum().item(); total+=len(y); losses+=loss.item()*len(y)
        sync(d); elapsed+=time.perf_counter()-start; va=evaluate(model,val,d)
        rows.append(dict(epoch=ep,train_acc=correct/total,val_acc=va,train_loss=losses/total,training_seconds=elapsed)); write(out/'history.csv',rows)
        if va>best: best=va; best_epoch=ep; torch.save(model.state_dict(),out/'best.pt')
        print(f'{name} epoch={ep} train={100*correct/total:.2f}% val={100*va:.2f}% loss={losses/total:.4f}',flush=True)
    model.load_state_dict(torch.load(out/'best.pt',map_location=d,weights_only=True)); te=evaluate(model,test,d)
    x=next(iter(test))[0].to(d); times=[]
    with torch.inference_mode():
        for _ in range(5): model(x)
        sync(d)
        for _ in range(20):
            t=time.perf_counter(); model(x); sync(d); times.append(time.perf_counter()-t)
    params=sum(p.numel() for p in model.parameters()); pb=sum(p.numel()*p.element_size() for p in model.parameters()); bb=sum(b.numel()*b.element_size() for b in model.buffers()); units=w*196+2*w*49
    result=dict(width=w,model='EN-'+str(m) if m else a.baseline,seed=s,best_epoch=best_epoch,val_acc=best,test_acc=te,trainable_params=params,parameter_bytes=pb,buffer_bytes=bb,model_tensor_bytes=pb+bb,conv_linear_macs=28*28*9*w+14*14*9*w*2*w+98*w*10,gaussian_evals=units*m*a.steps if a.engine=='exact' else 0,lookup_interpolations=units if m and a.engine=='lookup' else 0,training_seconds=elapsed,inference_ms_per_sample=1000*float(np.median(times))/len(x),minima_verified=m,engine=a.engine if m else 'none')
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True); return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--widths',default='8,16,32'); p.add_argument('--minima',default='4,8,16'); p.add_argument('--seeds',default='0'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=.001); p.add_argument('--weight-decay',type=float,default=.0001); p.add_argument('--alpha',type=float,default=.1); p.add_argument('--strength',type=float,default=.2); p.add_argument('--gamma',type=float,default=1.2); p.add_argument('--steps',type=int,default=8); p.add_argument('--dt',type=float,default=.04); p.add_argument('--engine',choices=['exact','lookup'],default='lookup'); p.add_argument('--grid-size',type=int,default=2049); p.add_argument('--baseline',choices=['tanh','relu'],default='tanh'); p.add_argument('--device',default='auto'); p.add_argument('--threads',type=int,default=4); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/fashion_energy'); a=p.parse_args()
    if not 0<=a.alpha<=1 or a.strength<=0 or a.gamma<=0 or a.steps<1 or a.dt<=0 or a.grid_size<2 or a.epochs<1: p.error('invalid energy configuration')
    torch.set_num_threads(a.threads); d=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    from torchvision import datasets,transforms
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.2860,),(.3530,))]); ds=datasets.FashionMNIST(a.data,train=True,download=True,transform=tf); ts=datasets.FashionMNIST(a.data,train=False,download=True,transform=tf)
    train,val=torch.utils.data.random_split(ds,[55000,5000],generator=torch.Generator().manual_seed(12345)); val=torch.utils.data.DataLoader(val,batch_size=a.batch_size); test=torch.utils.data.DataLoader(ts,batch_size=a.batch_size)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); (root/'config.json').write_text(json.dumps(vars(a),indent=2)); results=[]; print('Device:',d,flush=True)
    for w in map(int,a.widths.split(',')):
        for m in [0]+list(map(int,a.minima.split(','))):
            for s in map(int,a.seeds.split(',')):
                results.append(run(a,w,m,s,train,val,test,d,root)); write(root/'summary.csv',results)
if __name__=='__main__': main()
