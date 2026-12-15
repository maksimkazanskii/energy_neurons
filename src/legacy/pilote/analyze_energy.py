#!/usr/bin/env python3
"""Analyze learned AHN memory vectors and saved MNIST dynamics."""
import argparse
from pathlib import Path
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='results/ahn_mnist')
    p.add_argument('--epoch', type=int, default=None, help='Dynamics epoch (default: latest)')
    p.add_argument('--plots', action='store_true')
    args = p.parse_args()
    root = Path(args.results)
    checkpoint = root / 'model.pt'
    if not checkpoint.exists():
        raise SystemExit(f'Missing {checkpoint}')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    memories = state['bank.memories'].detach().numpy()
    n, k, d = memories.shape
    files = sorted(root.glob('dynamics_epoch_*.npz'))
    chosen = (root / f'dynamics_epoch_{args.epoch:02d}.npz') if args.epoch is not None else (files[-1] if files else None)
    data = np.load(chosen) if chosen is not None and chosen.exists() else None
    print(f'Checkpoint: {checkpoint}\nMemory shape: {memories.shape} (neurons, memories, dimensions)')
    print('NOTE: memory vectors are candidate attractors, not proven energy minima.')
    if data is not None:
        print(f'Diagnostics: {chosen}')
    np.set_printoptions(precision=4, suppress=True, linewidth=140)
    for i, m in enumerate(memories):
        dist = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=-1)
        upper = dist[np.triu_indices(k, 1)]
        print(f'\n=== Neuron {i} ===')
        for j, v in enumerate(m):
            extra = ''
            if data is not None and 'occupancy' in data:
                extra = f'  occupancy={data["occupancy"][i,j]:.6g}'
            print(f'  Memory {j}: {np.array2string(v)}{extra}')
        print(f'  Pairwise distances:\n{dist}')
        print(f'  Min pairwise distance: {upper.min():.6f} | Max: {upper.max():.6f}')
        if data is not None:
            if 'endpoint_spread' in data:
                print(f'  Endpoint spread: {data["endpoint_spread"][i]:.6g}')
            if 'local_min_hessian_eigenvalue' in data:
                print(f'  Min Hessian eigenvalue at tested endpoint: {data["local_min_hessian_eigenvalue"][i]:.6g}')
    if args.plots:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
        for i, ax in enumerate(axes.flat):
            ax.imshow(memories[i], aspect='auto', cmap='coolwarm')
            ax.set_title(f'Neuron {i}')
            ax.set_xlabel('Internal dimension')
            ax.set_ylabel('Memory index')
            ax.set_yticks(range(k))
        path = root / 'attractor_memories.png'
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f'\nSaved {path}')
        if data is not None and 'energy' in data:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(data['energy'], marker='o')
            ax.set(xlabel='Relaxation iteration', ylabel='Mean energy', title='Energy relaxation')
            fig.tight_layout()
            path = root / 'attractor_energy.png'
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f'Saved {path}')

if __name__ == '__main__':
    main()
