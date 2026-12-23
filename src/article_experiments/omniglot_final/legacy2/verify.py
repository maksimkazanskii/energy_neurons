from experiment import *
torch.set_num_threads(1)
torch.manual_seed(77)
for name in GRIDS:
    configs=list(candidates(name))
    assert len(configs)==(1 if name=='identity' else 40)
    old=[dict(zip(OLD[name],v)) for v in itertools.product(*OLD[name].values())]
    assert all(c in configs for c in old)
    rows=rank([dict(mse=i%7,accuracy=.1,params=c) for i,c in enumerate(configs)])
    assert all(r['params'] in finalists(name,rows) for r in [r for r in rows if r['params'] in old][:3])
for d in [256,768]:
    for name in EN:
        a=SimpleNamespace(**(BASE|dict(dim=d,solver='fp',steps=1,sigma=.5,gamma=.4)))
        b=engine.Bank(a,d,name,1)
        x=torch.rand(3,d)
        assert torch.equal(b.retrieve(x,x.bool()),x)
        for v in [torch.zeros(1,d),torch.ones(1,d)]:
            b.update(v)
        assert b.bytes()<=a.budget and (b.count==2).all()
        assert bool((b.w[:,:2]==1).all())==(name=='energy_mn_nohebb')
        mask=torch.rand_like(x)>.4
        mask[0]=False
        mask[1]=True
        q=x*mask
        z=b.retrieve(q,mask)
        assert torch.isfinite(z).all()
        k=b.k
        for i in range(3):
            block=q[i,:k]
            keep=mask[i,:k]
            dist=(b.c[0,:2]-block).square()
            if name in ['energy_m','energy_mn','energy_mn_nohebb']:
                dist=dist*keep*k/max(1,int(keep.sum()))
            act=b.w[0,:2]*torch.exp(-dist.sum(1)/(2*a.sigma**2*k))
            if name in ['energy_n','energy_mn','energy_mn_nohebb']:
                act=act/act.sum()
            f=a.gamma*a.sigma**2*k*keep
            expected=(act@b.c[0,:2]+f*block)/(act.sum()+f)
            assert torch.allclose(z[i,:k],expected,atol=2e-6),name
        a.gamma=0
        a.sigma=.1
        assert torch.isfinite(b.retrieve(x*100,x.bool())).all()
        assert torch.allclose(b.retrieve(x,x.bool()),b.retrieve(x,x.bool(),learning=True))
        # Same allocation radius regardless of sigma.
        b2=engine.Bank(a,d,name,1)
        for v in [torch.zeros(1,d),torch.ones(1,d)*.4]:
            b2.update(v)
        assert (b2.count==1).all()
print('Passed grid retention, fixed-point formula, stability and allocation tests.')
