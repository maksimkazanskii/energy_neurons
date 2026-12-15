# CIFAR-100 frozen transfer benchmark

Place this folder under `src/article_experiments/` in energy_neurons.
Run from the repository root. Requires torch, torchvision, numpy, pandas.
No tuning is performed. The actual Omniglot selected.json is required.

```bash
python src/article_experiments/cifar100_final/run_cifar100_final.py --dry-run
nice -n 15 python -u src/article_experiments/cifar100_final/run_cifar100_final.py --threads 4
python -u src/article_experiments/cifar100_final/analyze_cifar100_final.py --strict
```

Use --selection to override the default Omniglot selection path.
The benchmark uses CIFAR-100 training images as an unlabeled stream,
raw 16x16 RGB, spatially interleaved channels, no encoder. The official
test set is not used. Same L2 normalization, corruptions, evaluation
gallery, checkpoints, seeds and absolute memory budgets as Omniglot.
Reference includes all 12 original models; budget and capacity use the
original comparison sets. No steps/units sweeps. 320 logical runs,
255 distinct runs with reference reuse. Model-specific selected
parameters override defaults, including Hopfield steps. AE width and
bank capacity are computed from the same budget formulas, not fixed
to the Omniglot realized widths. External evaluation gallery is excluded
from model memory as in Omniglot. Logs are saved per run.
For a synthetic smoke run use --synthetic --section reference --seeds 0
with a separate --out folder. Never merge synthetic and real results.
