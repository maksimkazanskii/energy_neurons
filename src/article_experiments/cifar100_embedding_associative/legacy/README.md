# CIFAR-100 embedding associative memory

Standalone third distributed-memory experiment for Energy Neurons.
Uses frozen ImageNet-pretrained ResNet-18 pooled features (512 dimensions,
no PCA), normalized to L2 norm sqrt(512). The original memory engine
and all 14 models are retained.

## Run from the repository root

Install the project's dependencies (PyTorch, torchvision, NumPy,
matplotlib). The first run downloads CIFAR-100 and pretrained weights
if missing.

```bash
S=src/article_experiments/cifar100_embedding_associative_calibrated

# Development-only corruption calibration; must pass before tuning.
python -u "$S/run_embeddings.py" calibrate --threads 4

# Prepare development streams (101, 102, 103).
python -u "$S/run_embeddings.py" prepare --threads 4

# Tune all 13 trainable models; Identity needs no tuning.
nice -n 15 python -u "$S/run_embeddings.py" tune --threads 4

# Final reference evaluation on seeds 0–4.
nice -n 15 python -u "$S/run_embeddings.py" final --threads 4
python -u "$S/run_embeddings.py" report --threads 4

# All capacity, budget, unit-count and relaxation-depth experiments.
nice -n 15 python -u "$S/run_embeddings_sweeps.py" run --threads 4
python -u "$S/run_embeddings_sweeps.py" report --threads 4
```

Preview the complete experiment plan with
`python "$S/run_embeddings_sweeps.py" plan`.
The sweep runner also supports `--section capacity`, `budget`,
`mechanism`, `units`, `steps`, and `reference`.
Completed validated runs are reused on restart.

## Protocol

- Native 32x32 RGB images, corrupted before resizing to 128x128 for the encoder.
- Additive Gaussian noise scaled by the RMS of a fixed development image pool;
  one Bernoulli masking event per pixel shared by RGB channels.
- The calibration uses only development seed 101 and direct nearest-gallery
  Identity retrieval. It chooses five nonzero noise levels and four nonzero
  masking levels from fixed candidate grids, targeting prespecified accuracy
  levels. Zero is added to each axis, yielding 30 conditions.
- Calibration records and a frozen protocol are written to the output root.
  A coverage check stops the experiment if the selected grid is uninformative.
  If that happens, inspect the diagnostic and candidate CSVs before proceeding.
- No final evaluation stream or EN result is used to select corruption levels.
  Absolute corruption strengths differ from the raw-pixel experiment; compare
  methods within each protocol, not as identical corruption magnitudes.
- Two hyperparameters per tunable model, 25 grid settings on seed 101,
  three finalists evaluated across development seeds 101–103. Rank by
  mean retrieval accuracy, breaking ties by lower reconstruction MSE.
- Five final seeds, 5000 observations, 256 KiB persistent storage at reference.
  Clean gallery is external to model storage and used only during evaluation.
  Frozen encoder is shared external preprocessing (not charged to the
  associative store); embedding extraction time is reported separately.
- Capacity: 1000, 2000, 5000, 10000 observations.
- Budget: 64, 128, 256, 512 KiB.
- Local units: 1, 4, 16, 64.
- Relaxation depth: 1, 4, 8, 16, 32.
- All applicable models across 920 logical final runs, reusing equivalent
  reference configurations. No transfer experiment.

Outputs default to `results/article/cifar100_embeddings_calibrated`.
Do not reuse old embedding tuning or caches: the observation and corruption
protocol has changed. Use identical command-line settings and software
versions throughout. If changing the input size or protocol, use a new
root whose basename contains `embeddings_calibrated` and pass it to every
command. The protocol records source hashes and software versions.

This README and the pipeline update were prepared with AI assistance.
