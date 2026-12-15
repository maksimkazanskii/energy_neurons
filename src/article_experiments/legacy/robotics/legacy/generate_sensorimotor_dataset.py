"""Nonstationary synthetic multimodal grasp affordances.
Compatible array shapes with sensorimotor_memory.py; p now encodes
normalized load, orientation, and mode count plus fractional width.
Use this module's outcome for evaluation of these datasets only.
"""
import argparse
from pathlib import Path
import numpy as np

def _regions(p, modes):
    """Centers in normalized force-angle coordinates; equal total ellipse area."""
    p = np.asarray(p)
    load, orientation, width = np.moveaxis(p, -1, 0)
    offsets = np.linspace(-.66, .66, modes) if modes > 1 else np.array([0.])
    angle = orientation[..., None] + offsets
    force = load[..., None] + .10 * np.sin(3 * angle) + .09 * offsets
    rf = .22 * width[..., None] / np.sqrt(modes)
    ra = .32 / np.sqrt(modes)
    return force, angle, rf, ra


def outcome(p, a):
    """Vectorized feasibility; sign of width encodes topology via integer part."""
    p = np.asarray(p)
    a = np.asarray(a)
    modes = np.floor(p[..., 2]).astype(int)
    q = p.copy()
    q[..., 2] = p[..., 2] - modes
    force, angle = a[..., 0] / 40., a[..., 1]
    result = np.zeros(np.broadcast_shapes(p.shape[:-1], a.shape[:-1]), dtype=bool)
    for k in range(1, 5):
        cf, ca, rf, ra = _regions(q, k)
        valid = np.any(((force[..., None]-cf)/np.maximum(rf, 1e-8))**2 +
                       ((angle[..., None]-ca)/ra)**2 <= 1, axis=-1)
        result |= (modes == k) & valid
    return result.astype(float)


def generate(seed, n, objects, modes=3):
    rng = np.random.default_rng(seed)
    base = np.column_stack([rng.uniform(.32,.68,objects),
                            rng.uniform(-.10,.10,objects),
                            rng.uniform(.72,.95,objects)])
    groups_idx = np.array_split(rng.permutation(objects), 5)
    groups = np.empty(objects, dtype=np.int64)
    for gi, members in enumerate(groups_idx):
        groups[members] = gi
    order = np.array([0,1,2,3,4,0,2,4], dtype=np.int64)
    phase = np.arange(n)*len(order)//n
    # Persistent object-specific wear, plus abrupt and gradual environmental shifts.
    shifts = np.array([0., .12, -.10, .15, -.14, .08, -.06, .02])
    angles = np.array([0., -.08, .08, -.06, .06, .04, -.04, 0.])
    mix = rng.normal(0,.65,(12,12))
    bias = rng.normal(0,.08,12)
    ids = np.empty(n,dtype=np.int64)
    for ph in range(8):
        mask = phase == ph
        ids[mask] = rng.choice(groups_idx[order[ph]], mask.sum())
    a = np.column_stack([rng.uniform(0,40,n),rng.uniform(-1,1,n)])
    wear = np.zeros(objects)
    state = np.empty(n)
    for i, obj in enumerate(ids):
        state[i] = wear[obj]
        wear[obj] = min(1., .995*wear[obj]+.025*(a[i,0]/40)**2)

    def sample(ids, ph, progress, state, actions):
        b = base[ids]
        load = np.clip(b[:,0]+shifts[ph]+.045*np.sin(2*np.pi*progress)+.05*state,.24,.76)
        orient = np.clip(b[:,1]+angles[ph]+.035*np.cos(2*np.pi*progress),-.16,.16)
        width = b[:,2]*(1-.15*state)
        p = np.column_stack([load,orient,modes+width]).astype(np.float32)
        # Pre-action sensing only: no executed action or outcome in features.
        z = np.column_stack([b,load,orient,width,state,
                             shifts[ph],angles[ph],load*width,
                             np.sin(4*orient),np.cos(3*load)])
        s = np.tanh(z@mix+bias)+rng.normal(0,.025,(len(ids),12))
        actions = actions.astype(np.float32)
        return s.astype(np.float32),actions,p,outcome(p,actions)

    progress = (np.arange(n)*8/n)%1
    s,a,p,r = sample(ids,phase,progress,state,a)
    # Fixed evaluation pool spanning all regimes, independent actions and noise.
    test_ids = np.repeat(np.arange(objects),80)
    test_phase = np.tile(np.repeat(np.arange(8),10),objects)
    test_progress = rng.random(len(test_ids))
    test_state = rng.uniform(0,.55,len(test_ids))
    ta = np.column_stack([rng.uniform(0,40,len(test_ids)),rng.uniform(-1,1,len(test_ids))])
    ts,ta,tp,tr = sample(test_ids,test_phase,test_progress,test_state,ta)
    return dict(s=s,a=a,p=p,r=r,phase=phase,ids=ids,
                test_s=ts,test_a=ta,test_p=tp,test_r=tr,test_ids=test_ids,
                groups=groups,order=order,base_properties=base,
                train_context=phase,test_context=test_phase,
                train_wear=state,test_wear=test_state,
                schema_version=np.int32(4),modes=np.int32(modes))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/sensorimotor_nonstationary")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--interactions", type=int, default=50000)
    ap.add_argument("--objects", type=int, default=500)
    ap.add_argument("--modes", type=int, choices=[1,2,3,4], default=3)
    args = ap.parse_args()
    if args.objects < 25 or args.interactions < 8:
        ap.error("need --objects >=25 and --interactions >=8")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        d = generate(seed, args.interactions, args.objects, args.modes)
        path = out / f"seed_{seed}.npz"
        np.savez_compressed(path, **d)
        print(
            f"{path} | train={len(d['s'])} test={len(d['test_s'])} "
            f"| success={d['r'].mean():.3f} test={d['test_r'].mean():.3f} "
            f"| s={d['s'].shape} a={d['a'].shape} p={d['p'].shape}"
        )


if __name__ == "__main__":
    main()
