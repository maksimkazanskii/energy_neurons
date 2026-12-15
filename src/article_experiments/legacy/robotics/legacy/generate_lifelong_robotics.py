"""Synthetic lifelong IK benchmark. NumPy only. See --help.
25 distinct ordered planar R/P joint topologies, 2--6 joints.
Canonical IK targets use a reference posture: the first n-2 joints are
specified as a seed, and the last two are solved analytically. This makes
redundant IK well posed. End-effector target is planar position, not orientation.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np

# Every chain ends in RR, RP, PR or PP; PP uses orthogonal local axes.
FAMILIES = ['RR','RP','PR','PP','RRR','RRP','RPR','RPP','PRR','PRP','PPR','PPP','RRRR','RRRP','RRPR','RPRR','PRRR','RPRP','PRPR','PPRR','RRRRR','RPRPR','PRRRP','RRRRRR','RPRPRR']
MAX=6

def fk(q, types, lengths, offsets, axes):
    p=np.zeros(q.shape[:-1]+(2,)); angle=np.zeros(q.shape[:-1])
    for j,t in enumerate(types):
        if t=='R':
            angle=angle+q[...,j]+offsets[j]
            p+=lengths[j]*np.stack([np.cos(angle),np.sin(angle)],-1)
        else:
            a=angle+axes[j]; p+=(lengths[j]+q[...,j]+offsets[j])[...,None]*np.stack([np.cos(a),np.sin(a)],-1)
    return p,angle

def sample(rng,n,types,L,O,A,branch):
    d=len(types); q=np.zeros((n,MAX)); prefix=d-2
    for j,t in enumerate(types):
        q[:,j]=rng.uniform(-1.2,1.2,n) if t=='R' else rng.uniform(-.3,.3,n)
    # Select a unique local IK branch for the terminal pair.
    a,b=types[-2:]
    if a+b=='RR': q[:,d-1]=branch*rng.uniform(.35,2.3,n)-O[d-1]
    if a+b=='RP': q[:,d-1]=rng.uniform(.25,.65,n)-O[d-1] # positive radial extension
    if a+b=='PR':
        # terminal revolute angle relative to prismatic axis: cos sign fixed
        q[:,d-1]=A[d-2]+branch*rng.uniform(-1.1,1.1,n)-O[d-1] if branch==1 else A[d-2]+np.pi+rng.uniform(-1.1,1.1,n)-O[d-1]
    target,_=fk(q,types,L,O,A)
    base,ang=fk(q,types[:prefix],L,O,A)
    delta=target-base; c=np.cos(ang); s=np.sin(ang)
    x=c*delta[:,0]+s*delta[:,1]; y=-s*delta[:,0]+c*delta[:,1]
    i,j=d-2,d-1
    if a+b=='RR':
        v=branch*np.arccos(np.clip((x*x+y*y-L[i]**2-L[j]**2)/(2*L[i]*L[j]),-1,1))
        u=np.arctan2(y,x)-np.arctan2(L[j]*np.sin(v),L[i]+L[j]*np.cos(v))
        q[:,i]=u-O[i]; q[:,j]=v-O[j]
    elif a+b=='RP':
        # terminal P axis is zero relative to preceding R
        q[:,i]=np.arctan2(y,x)-O[i]; q[:,j]=np.hypot(x,y)-L[i]-L[j]-O[j]
    elif a+b=='PR':
        ca,sa=np.cos(A[i]),np.sin(A[i]); u=ca*x+sa*y; v=-sa*x+ca*y
        t=np.arcsin(np.clip(v/L[j],-1,1)); t=t if branch==1 else np.pi-t
        q[:,j]=A[i]+t-O[j]; q[:,i]=u-L[j]*np.cos(t)-L[i]-O[i]
    else:
        mat=np.array([[np.cos(A[i]),np.cos(A[j])],[np.sin(A[i]),np.sin(A[j])]])
        q[:,i:j+1]=np.linalg.solve(mat,np.stack([x,y])).T-L[i:j+1]-O[i:j+1]
    check,_=fk(q,types,L,O,A); err=np.max(np.linalg.norm(check-target,axis=1))
    if err>1e-8: raise RuntimeError(f'FK mismatch {types}: {err}')
    # Encode revolute joints as sin/cos, prismatic joints as scalar + zero.
    mask=np.zeros((n,MAX,2)); yout=np.zeros_like(mask)
    for k,t in enumerate(types):
        mask[:,k,0]=1
        if t=='R': mask[:,k,1]=1; yout[:,k,0]=np.sin(q[:,k]); yout[:,k,1]=np.cos(q[:,k])
        else: yout[:,k,0]=q[:,k]
    typ=np.zeros((MAX,2)); typ[:d]=[[t=='R',t=='P'] for t in types]
    ref=np.zeros((n,MAX,2)); ref[:,:prefix]=yout[:,:prefix]
    # 2 target + 12 type + 6 length + 6 offset + 6 axis + 1 branch + 12 reference =45
    desc=np.concatenate([typ.ravel(),L,O,A,[branch]])
    X=np.concatenate([target,np.broadcast_to(desc,(n,len(desc))),ref.reshape(n,-1)],1)
    return X.astype('f'),yout.reshape(n,-1).astype('f'),mask.reshape(n,-1).astype('f'),q.astype('f'),float(err)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--robots-per-family',type=int,default=20); p.add_argument('--train',type=int,default=256); p.add_argument('--val',type=int,default=64); p.add_argument('--test',type=int,default=128); p.add_argument('--seed',type=int,default=0); p.add_argument('--protocol',choices=['sequential','random','recurring'],default='recurring'); p.add_argument('--out',default='data/lifelong_robotics'); a=p.parse_args()
    if min(a.robots_per_family,a.train,a.val,a.test)<1: p.error('counts must be positive')
    if a.protocol=='recurring' and a.train<2: p.error('recurring requires >=2 train samples')
    rng=np.random.default_rng(a.seed); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    data={k:[] for k in ['train','val','test']}; meta=[]; worst=0
    for f,types in enumerate(FAMILIES):
        for r in range(a.robots_per_family):
            d=len(types); L=np.zeros(MAX); O=L.copy(); A=L.copy(); L[:d]=rng.uniform(.65,1.35,d); O[:d]=rng.uniform(-.35,.35,d); branch=int(rng.choice([-1,1]))
            for j,t in enumerate(types):
                if t=='P': A[j]=rng.choice([0.,np.pi/2])
            if types[-2:]=='RP': A[d-1]=0
            if types[-2:]=='PP': A[d-2:d]=[0,np.pi/2]
            rid=len(meta); meta.append(dict(robot=rid,family=f,types=types,lengths=L.tolist(),offsets=O.tolist(),axes=A.tolist(),branch=branch))
            for split,n in [('train',a.train),('val',a.val),('test',a.test)]:
                sr=np.random.default_rng(np.random.SeedSequence([a.seed,rid,{'train':1,'val':2,'test':3}[split]])); X,Y,M,Q,e=sample(sr,n,types,L,O,A,branch); worst=max(worst,e); data[split].append((X,Y,M,Q,np.full(n,rid),np.full(n,f)))
    arrays={}
    for split,rows in data.items():
        for key,values in zip(['x','y','mask','q','robot','family'],zip(*rows)): arrays[f'{split}_{key}']=np.concatenate(values)
    nr=len(meta); famorder=rng.permutation(25); order=np.concatenate([rng.permutation(np.arange(f*a.robots_per_family,(f+1)*a.robots_per_family)) for f in famorder]);
    if a.protocol=='random': order=rng.permutation(nr)
    blocks=[rng.permutation(np.arange(r*a.train,(r+1)*a.train)) for r in order]
    if a.protocol=='recurring':
        # Reserve half of each robot's unique observations for a later revisit.
        cut=a.train//2; revisit=rng.permutation(nr); stream=np.concatenate([b[:cut] for b in blocks]+[blocks[k][cut:] for k in revisit])
    else: stream=np.concatenate(blocks)
    assert np.array_equal(np.sort(stream),np.arange(nr*a.train))
    arrays['stream_order']=stream; np.savez_compressed(out/'dataset.npz',**arrays)
    (out/'metadata.json').write_text(json.dumps(dict(settings=vars(a),families=FAMILIES,robots=meta,max_fk_error=worst,input_dim=45,output_dim=12,reference_prefix=True),indent=2))
    print(f'{nr} robots, {len(FAMILIES)} families, {len(stream)} stream examples; max FK error={worst:.3g}; saved {out}')
if __name__=='__main__': main()
