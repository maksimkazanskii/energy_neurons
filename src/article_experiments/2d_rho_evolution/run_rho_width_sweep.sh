#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root (energy_neurons).
ROOT="results/article/rho_capacity_width_sweep_sep035_noise015"
SIGMAS=(0.15 0.18 0.22 0.26 0.30)
SEEDS=(0 1 2 3 4)
mkdir -p "$ROOT"
# Separate output root prevents mixing old separation=0.48 results with new runs.

for sigma in "${SIGMAS[@]}"; do
  sigma_dir="$ROOT/sigma_${sigma}"
  mkdir -p "$sigma_dir"
  for seed in "${SEEDS[@]}"; do
    out="$sigma_dir/seed_${seed}"
    echo "=== sigma=$sigma seed=$seed ==="
    python -u -m src.article_experiments.2d_rho_evolution.plot_energy_neurons_rho \
      --source src/article_experiments/core/one_neuron_adaptive_gaussian.py \
      --rhos 0,0.5,0.8,0.9,0.95,0.975,1 \
      --memories 5,10,20,40 \
      --steps-per-pattern 1600 \
      --sigma "$sigma" \
      --seed "$seed" \
      --min-separation 0.35 \
      --input-noise 0.015 \
      --cmap viridis \
      --color-mode relative \
      --out "$out" | tee "$sigma_dir/seed_${seed}.log"
  done
done

python - "$ROOT" <<'PY'
import csv
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
rows = []
for path in sorted(root.glob('sigma_*/seed_*/summary.csv')):
    sigma = path.parent.parent.name.removeprefix('sigma_')
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            rows.append({'sigma': sigma, **row})
if not rows:
    raise SystemExit('No summary.csv files found')
with (root / 'combined_summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Saved {len(rows)} rows to {root / "combined_summary.csv"}')
PY
