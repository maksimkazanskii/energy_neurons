import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

class AttractorBank(nn.Module):
    def __init__(self, channels=8, dim=8, k=4, beta=8., step=.1, iterations=8, hebb=.001):
        super().__init__()
        self.channels,self.dim,self.k=channels,dim,k
        self.beta,self.step,self.iterations,self.hebb=beta,step,iterations,hebb
        self.proj=nn.Parameter(torch.randn(channels,dim)*.2)
        m=F.normalize(torch.randn(channels,k,dim),dim=-1)*.7
        self.register_buffer('memories',m)
        self.readout=nn.Parameter(torch.randn(channels,dim)/dim**.5)
    def drive(self,x):
        return x[:,:,None]*self.proj[None,:,:]
    def energy(self,z,u):
        scores=torch.einsum('bcd,ckd->bck',z,self.memories)
        return (.5*(z-u).square().sum(-1)-torch.logsumexp(self.beta*scores,dim=-1)/self.beta)
    def dynamics(self,u,z0=None,iterations=None,trace=False):
        z=u if z0 is None else z0
        states=[z.detach().clone()] if trace else None
        for _ in range(self.iterations if iterations is None else iterations):
            scores=torch.einsum('bcd,ckd->bck',z,self.memories)
            p=torch.softmax(self.beta*scores,dim=-1)
            retrieved=torch.einsum('bck,ckd->bcd',p,self.memories)
            z=z-self.step*(z-u-retrieved)
            if trace: states.append(z.detach().clone())
        return (z,torch.stack(states)) if trace else z
    def forward(self,x):
        u=self.drive(x)
        z=self.dynamics(u)
        return (z*self.readout[None,:,:]).sum(-1),z
    @torch.no_grad()
    def hebbian(self,z):
        scores=torch.einsum('bcd,ckd->bck',z,self.memories)
        p=torch.softmax(self.beta*scores,dim=-1)
        targets=torch.einsum('bck,bcd->ckd',p,z)/(p.sum(0)[:,:,None]+1e-8)
        rate=self.hebb*(p.mean(0)>0.001).float()[:,:,None]
        self.memories.add_(rate*(targets-self.memories))

class Net(nn.Module):
    def __init__(self,attractor=True):
        super().__init__()
        self.conv=nn.Conv2d(1,8,3,padding=1)
        self.bank=AttractorBank() if attractor else None
        self.fc=nn.Linear(8,10)
    def forward(self,x):
        x=F.avg_pool2d(F.relu(self.conv(x)),2).mean((2,3))
        if self.bank is not None: x,z=self.bank(x)
        else: z=None
        return self.fc(x),z

def diagnostic(net,images,out,epoch):
    bank=net.bank
    net.eval()
    with torch.no_grad():
        x=F.avg_pool2d(F.relu(net.conv(images)),2).mean((2,3))
        u=bank.drive(x)
        z,states=bank.dynamics(u,trace=True)
        energies=torch.stack([bank.energy(s,u).mean() for s in states]).cpu().numpy()
        residuals=(states[1:]-states[:-1]).norm(dim=-1).mean((1,2)).cpu().numpy()
        probs=torch.softmax(bank.beta*torch.einsum('bcd,ckd->bck',z,bank.memories),dim=-1)
        occupancy=probs.mean(0).cpu().numpy()
        distances=torch.cdist(bank.memories,bank.memories).cpu().numpy()
        # Multiple initializations under a fixed drive, with long relaxation.
        one=u[:1].expand(16,-1,-1)
        starts=one+torch.randn_like(one)*.8
        end,trajectories=bank.dynamics(one,starts,iterations=200,trace=True)
        final_residual=(trajectories[-1]-trajectories[-2]).norm(dim=-1).mean().item()
        endpoint_spread=end.std(dim=0).norm(dim=-1).cpu().numpy()
        # A finite-difference local stability diagnostic (largest eigenvalue of Hessian).
        # For E=0.5||z-u||^2 - beta^-1 logsumexp(beta m.z): H=I-beta Cov_p(m).
        zstar=end.mean(0)
        p=torch.softmax(bank.beta*torch.einsum('cd,ckd->ck',zstar,bank.memories),dim=-1)
        mu=torch.einsum('ck,ckd->cd',p,bank.memories)
        diff=bank.memories-mu[:,None,:]
        covariance=torch.einsum('ck,ckd,cke->cde',p,diff,diff)
        hess=torch.eye(bank.dim,device=u.device)[None]-bank.beta*covariance
        min_eig=torch.linalg.eigvalsh(hess).min(-1).values.cpu().numpy()
        np.savez(out/f'dynamics_epoch_{epoch:02d}.npz',energy=energies,residual=residuals,occupancy=occupancy,memory_distances=distances,endpoint_spread=endpoint_spread,local_min_hessian_eigenvalue=min_eig,final_residual=final_residual,memories=bank.memories.cpu().numpy(),states=states.cpu().numpy(),multi_start_trajectories=trajectories[:, :, 0, :].cpu().numpy())
        return {'energy_start':float(energies[0]),'energy_end':float(energies[-1]),'residual_last':float(residuals[-1]),'occupancy_min':float(occupancy.min()),'endpoint_spread_mean':float(endpoint_spread.mean()),'hessian_min_eigenvalue':float(min_eig.min()),'long_run_residual':final_residual}

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--epochs',type=int,default=5)
    a.add_argument('--batch-size',type=int,default=128)
    a.add_argument('--train-limit',type=int,default=0)
    a.add_argument('--device',default='auto')
    a.add_argument('--out',default='results/ahn_mnist')
    a.add_argument('--seed',type=int,default=42)
    args=a.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device=('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    transform=transforms.ToTensor()
    train=datasets.MNIST('data',train=True,download=True,transform=transform)
    test=datasets.MNIST('data',train=False,download=True,transform=transform)
    if args.train_limit:train=Subset(train,range(min(args.train_limit,len(train))))
    tr=DataLoader(train,batch_size=args.batch_size,shuffle=True)
    te=DataLoader(test,batch_size=256,shuffle=False)
    net=Net(True).to(device);opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.001)
    fixed=next(iter(te))[0][:32].to(device)
    history=[];previous=net.bank.memories.detach().clone()
    for epoch in range(args.epochs+1):
        if epoch:
            net.train();loss_sum=0;correct=0;count=0
            for images,labels in tr:
                images,labels=images.to(device),labels.to(device)
                opt.zero_grad();logits,z=net(images)
                loss=F.cross_entropy(logits,labels);loss.backward();opt.step()
                with torch.no_grad():net.bank.hebbian(z.detach())
                loss_sum+=loss.item()*len(labels);correct+=(logits.argmax(-1)==labels).sum().item();count+=len(labels)
            print(f'epoch {epoch}: train loss={loss_sum/count:.4f} accuracy={correct/count:.4f}',flush=True)
        net.eval();correct=0;total=0
        with torch.no_grad():
            for images,labels in te:
                logits,_=net(images.to(device));correct+=(logits.argmax(-1).cpu()==labels).sum().item();total+=len(labels)
        stats=diagnostic(net,fixed,out,epoch)
        drift=(net.bank.memories-previous).norm(dim=-1).mean().item();previous=net.bank.memories.detach().clone()
        row={'epoch':epoch,'test_accuracy':correct/total,'memory_drift':drift,**stats}
        history.append(row)
        print(json.dumps(row),flush=True)
        with (out/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerows(history)
        torch.save(net.state_dict(),out/'model.pt')
    print('Saved metrics.csv, model.pt and dynamics_epoch_XX.npz to',out,flush=True)
if __name__=='__main__':main()
