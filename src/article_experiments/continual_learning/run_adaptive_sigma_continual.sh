#!/usr/bin/env bash
set -euo pipefail
cd /Users/maksimkazanskii2/Desktop/energy_neurons
python -u src/article_experiments/continual_learning/one_neuron_adaptive_sigma_continual.py \
  --dims 2,4,8,16,32,64,128,256,512 \
  --tasks 10 --groups-per-task 5 \
  --steps-per-pattern 1600 \
  --seeds 0,1,2,3,4 \
  --rhos 0.95 \
  --sigma 0.20 --sigma-reference-dim 2 \
  --sigma-scaling capped --sigma-cap 0.60 \
  --allocation-mode noise-aware --noise-factor 1.5 \
  --min-separation 0.68 \
  --out results/article/adaptive_sigma_continual
