# Energy Neurons — Two Spirals experiments

Three experiments evaluate multidimensional Energy Neurons against a matched MLP: architectural feasibility (E1), the contribution of relaxation (E2), and the effect of local Hebbian plasticity (E3).

## Setup

Run all commands from the directory containing the seven Python scripts. Use their canonical filenames (remove upload suffixes such as `(2)` or `(3)`):

- `spirals_multidimensional.py`
- `table_spirals_multidimensional.py`
- `spirals_alpha_sweep.py`
- `table_spirals_alpha.py`
- `spirals_hebb_dynamics.py`
- `plot_spirals_dataset.py`
- `plot_spiral_architechture.py`

```bash
python -m pip install torch numpy matplotlib
```

All experiments use CPU/FP32, seeds 0–4, 1,000 training and 1,000 independently generated test samples, two spiral turns, Gaussian noise SD 0.08, Adam (learning rate 0.001), batch size 64, and 500 epochs. Energy neurons have internal dimensions 2 and network width in the first and second hidden layers, respectively. Fixed and Hebbian models share an epoch-300 checkpoint; local adaptation occurs before epochs 301, 326, ..., 476. Reported statistics are mean ± sample standard deviation.

## E1 — Width and initial number of wells

Compare a conventional MLP, fixed Energy Neurons, and periodically adapted Hebbian Energy Neurons across widths 4, 6, 8, 10 and initial Gaussian basis counts 4, 8, 16. Use relaxation mixing coefficient alpha = 0.5. This evaluates accuracy, detected minima, storage and computational overhead at matched trainable parameter counts.

Run five seed workers in parallel (140 model runs):

```bash
mkdir -p results/spirals_multidimensional_5seeds
for seed in 0 1 2 3 4; do
    out="results/spirals_multidimensional_5seeds/seed_${seed}"
    mkdir -p "$out"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -u spirals_multidimensional.py \
        --widths 4,6,8,10 --minima 4,8,16 --seeds "$seed" \
        --epochs 500 --hebb-epoch 300 --hebb-interval 25 \
        --hebb-passes 1 --hebb-eta 0.0001 --rho 0.95 \
        --max-basis 32 --novelty 2.0 --decay 0.0001 \
        --max-weight 0.1 --initial-weight 0.001 \
        --alpha 0.5 --steps 8 --eval-every 10 --threads 1 \
        --plots --out "$out" > "$out/run.log" 2>&1 &
done
wait
```

Aggregate results:

```bash
python table_spirals_multidimensional.py --root results/spirals_multidimensional_5seeds
```

Outputs: `comparison.csv`, `comparison.md`, per-run histories, metrics, model checkpoints, decision boundaries and landscape plots. Preserve `warmup.pt` checkpoints for E3.

## E2 — Relaxation mixing coefficient

Sweep alpha = 0, 0.1, 0.25, 0.5, 0.75, 1 at widths 4, 6, 8, 10 with eight initial bases per neuron. Alpha controls the mixture `(1-alpha)*u + alpha*z`, where `z` is the state after eight relaxation steps. Alpha = 0 bypasses relaxation in the readout; alpha = 1 removes the explicit residual bypass. Compare fixed and Hebbian variants with the MLP.

Run after E1:

```bash
python -u spirals_alpha_sweep.py --workers 5 --root results/spirals_alpha
python table_spirals_alpha.py \
    --root results/spirals_alpha \
    --e1 results/spirals_multidimensional_5seeds
```

The launcher runs five new alpha values (300 model runs, including repeated MLP controls). The aggregator reuses alpha = 0.5 and the MLP baselines from E1, yielding 240 Energy Neuron results plus 20 MLP results. Add `--plots` to the launcher if per-run landscape and boundary plots are desired.

Outputs: `results/spirals_alpha/comparison.csv` and `alpha_accuracy.pdf`, with paired accuracy differences and mean ± SD.

## E3 — Hebbian landscape dynamics

At width 8, eight initial bases and alpha = 0.5, branch from the same E1 epoch-300 fixed checkpoint for each seed. Compare a frozen landscape (eta = 0) with local adaptation at eta = 0.0001, 0.001, 0.01. Continue backpropagation to epoch 500, applying eight local interventions at 25-epoch intervals. Measure relative gradient-field change on frozen epoch-300 test cues, numerically detected minima per neuron, and immediate test accuracy change before further backpropagation.

Run after E1 (20 continuation branches, five parallel seed workers):

```bash
python -u spirals_hebb_dynamics.py \
    --e1 results/spirals_multidimensional_5seeds \
    --out results/spirals_hebb_dynamics \
    --seeds 0,1,2,3,4 --etas 0,0.0001,0.001,0.01 \
    --epochs 500 --plots
```

Regenerate aggregate statistics and figures without retraining:

```bash
python spirals_hebb_dynamics.py --out results/spirals_hebb_dynamics --stats-only
```

Outputs: `comparison.csv`, `dynamics.pdf`, `accuracy.pdf`, per-seed `events.csv`, `history.csv`, branch checkpoints and first-intervention landscape plots.

## Paper figures — Dataset and architecture

Generate the Two Spirals dataset scatter plot and the schematic Energy Neuron architecture (no training required):

```bash
python plot_spirals_dataset.py
python plot_spiral_architechture.py
```

Both scripts save PDF and 300-dpi PNG versions in `results/visualization/`: `two_spirals_dataset` and `two_spirals_architecture`. The architecture script uses Matplotlib 3.8 or newer.

## Notes

- E2 and E3 depend on E1; they can be run independently of each other once E1 is complete.
- E1 and E2 tables may include incomplete configurations; verify five seeds per row. Training commands are not resume commands and can overwrite previous outputs.
- Detected minima are numerical estimates, not exhaustive counts. Relative gradient changes depend on the reference gradient norm. Equal trainable parameter counts do not imply equal total storage or compute.
- Earlier exploratory E1 runs at widths 12, 14 and 16 are outside the four-width primary matrix documented here; retain and report any completed exploratory results separately.
