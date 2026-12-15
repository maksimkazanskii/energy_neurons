"""Online joint memory benchmark. NumPy only. All models see identical logged experiences."""
import argparse,csv,time
from pathlib import Path
import numpy as np
from generate_sensorimotor_dataset import outcome

class Memory:
    def __init__(self,mode,cap,sigma,novelty,eta,steps,seed):
        self.mode,self.cap,self.sigma,self.novelty,self.eta,self.steps=mode,cap,sigma,novelty,eta,steps
        self.rng=np.random.default_rng(seed); self.c=np.zeros((cap,15)); self.w=np.ones(cap); self.count=np.zeros(cap); self.n=0; self.t=0
    def update(self,x):
        self.t+=1
        if self.mode in ('knn','hopfield'):
            j=self.n if self.n<self.cap else self.rng.integers(self.t)
            if j<self.cap: self.c[j]=x; self.n=min(self.n+1,self.cap)
            return
        if self.mode=='fixed' and self.n==self.cap: return
        if self.n:
            d=np.sum((self.c[:self.n]-x)**2,axis=1); j=int(d.argmin())
        else: d=np.array([]); j=0
        if self.n<self.cap and (self.mode=='fixed' or not self.n or d[j]>self.novelty**2*self.sigma**2):
            j=self.n; self.c[j]=x; self.count[j]=1; self.w[j]=1; self.n+=1; return
        if self.mode=='fixed': return
        if self.mode in ('kmeans','gmm'):
            self.count[j]+=1; self.c[j]+=(x-self.c[j])/self.count[j]; self.w[j]=self.count[j] if self.mode=='gmm' else 1
        elif self.mode in ('hebbian','one_step'):
            pre=np.exp(-d/(2*self.sigma**2)); z=self.relax(x[None,:],np.ones_like(x[None,:],dtype=bool),soft=True)[0]
            post=np.exp(-np.sum((self.c[:self.n]-z)**2,axis=1)/(2*self.sigma**2))
            self.w[:self.n]=np.minimum(10,self.w[:self.n]+self.eta*pre*(.95*pre+.05*post))
        # allocation-only and Hebbian keep centers fixed after allocation.
    def relax(self,q,mask,soft=False):
        if not self.n: return q.copy()
        c=self.c[:self.n]; w=self.w[:self.n]; z=q.copy()
        dist=np.sum(((q[:,None,:]-c)*mask[:,None,:])**2,axis=2)
        logits=-dist/(2*self.sigma**2)+np.log(w)
        if self.mode=='knn':
            ix=np.argsort(dist,axis=1)[:,:min(5,self.n)]; pred=c[ix].mean(axis=1); return np.where(mask,q,pred)
        if self.mode in ('gmm','kmeans'):
            logits-=logits.max(axis=1,keepdims=True); h=np.exp(logits); pred=h@c/h.sum(axis=1,keepdims=True); return np.where(mask,q,pred)
        # Initialize missing dimensions from the best observed-compatible component.
        z=np.where(mask,q,c[logits.argmax(axis=1)])
        steps=1 if self.mode=='one_step' else self.steps
        for _ in range(steps):
            d=np.sum((z[:,None,:]-c)**2,axis=2); h=-d/(2*self.sigma**2)+np.log(w); h-=h.max(axis=1,keepdims=True); h=np.exp(h); pred=h@c/h.sum(axis=1,keepdims=True)
            z=(pred+q)/2 if soft else np.where(mask,q,pred)
        return z
    def bytes(self): return self.c.nbytes+self.w.nbytes+self.count.nbytes

def encode(s,a,r): return np.concatenate([s/np.sqrt(12),a/np.array([40,1]),np.asarray(r)[...,None]],axis=-1)

def evaluate(model,d,phase,missing,seed):
    rng=np.random.default_rng(seed); seen=np.unique(d['order'][:phase+1]); ix=np.isin(d['groups'][d['test_ids']],seen)
    s=d['test_s'][ix]; a=d['test_a'][ix]; r=d['test_r'][ix]; p=d['test_p'][ix]; groups=d['groups'][d['test_ids'][ix]]
    x=encode(s,a,r); mask=np.ones_like(x,dtype=bool); mask[:,:12]=rng.random((len(x),12))>=missing
    # Outcome prediction from observed action and partial sensory state.
    m=mask.copy(); m[:,-1]=False; q=np.where(m,x,0); pred=model.relax(q,m)[:,-1]; acc=np.mean((pred>=.5)==r)
    # Inverse inference: condition on success, infer both action dimensions.
    m=mask.copy(); m[:,12:14]=False; q=np.where(m,x,0); q[:,-1]=1; z=model.relax(q,m); action=np.clip(z[:,12:14], [0,-1],[1,1])*[40,1]; success=outcome(p,action)
    # Reconstruction of withheld sensory dimensions with action/outcome known.
    z=model.relax(np.where(mask,x,0),mask); hidden=~mask[:,:12]; rmse=np.sqrt(np.mean((z[:,:12][hidden]-x[:,:12][hidden])**2)*12) if hidden.any() else 0.
    current=groups==d['order'][phase]; old=~current
    return dict(outcome_accuracy=acc,grasp_success=success.mean(),current_success=success[current].mean(),old_success=success[old].mean() if old.any() else float('nan'),sensor_rmse=rmse,centers=model.n,memory_bytes=model.bytes())

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--data',default='data/sensorimotor'); ap.add_argument('--out',default='results/sensorimotor/pilot'); ap.add_argument('--seeds',nargs='+',type=int,default=[0]); ap.add_argument('--models',nargs='+',choices=['knn','kmeans','gmm','hopfield','fixed','allocation','hebbian','one_step'],default=['knn','kmeans','gmm','hopfield','fixed','allocation','hebbian','one_step']); ap.add_argument('--capacity',nargs='+',type=int,default=[64]); ap.add_argument('--sigma',type=float,default=.35); ap.add_argument('--novelty',type=float,default=1); ap.add_argument('--eta',type=float,default=.035); ap.add_argument('--steps',type=int,default=8); ap.add_argument('--missing',nargs='+',type=float,default=[0,.25,.5,.75]); args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rows=[]
    for seed in args.seeds:
        with np.load(Path(args.data)/f'seed_{seed}.npz') as f: d=dict(f)
        x=encode(d['s'],d['a'],d['r'])
        for cap in args.capacity:
            for mode in args.models:
                model=Memory(mode,cap,args.sigma,args.novelty,args.eta,args.steps,seed); start=time.perf_counter()
                for i,v in enumerate(x):
                    model.update(v)
                    if i+1==len(x) or d['phase'][i+1]!=d['phase'][i]:
                        phase=int(d['phase'][i]);
                        for missing in args.missing:
                            metrics=evaluate(model,d,phase,missing,seed+phase*100); row=dict(seed=seed,model=mode,capacity=cap,phase=phase,interactions=i+1,missing=missing,**metrics,elapsed=time.perf_counter()-start); rows.append(row)
                        print(seed,cap,mode,phase,'success',round(rows[-1]['grasp_success'],3),flush=True)
                with (out/'metrics.csv').open('w',newline='') as f: writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(out/'metrics.csv')
if __name__=='__main__': main()
