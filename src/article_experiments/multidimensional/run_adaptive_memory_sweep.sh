#!/usr/bin/env bash
set -euo pipefail
cd /Users/maksimkazanskii2/Desktop/energy_neurons
for N in 10 20 40 80; do
  echo "=== Starting N=$N ==="
  python -u src/article_experiments/core/one_neuron_adaptive_gaussian.py \
    --dims 1,2,4,8,16,32,64,128,256,512 \
    --memories "$N" \
    --seeds 0,1,2,3,4 \
    --rhos 0.95 \
    --min-separation 0.12 \
    --sigma 0.20 \
    --sigma-reference-dim 2 \
    --sigma-scaling capped \
    --sigma-cap 0.60 \
    --skip-barriers \
    --out "results/article/adaptive_memory_sweep/N${N}"
done
