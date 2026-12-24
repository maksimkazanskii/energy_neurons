# Gallery-free CIFAR-100 embedding associative memory

Standalone third benchmark. Raw 32x32 RGB images are corrupted with Gaussian noise and shared-RGB spatial masking before resizing to 128x128 and encoding with frozen ImageNet ResNet-18. Native 512-dimensional features, L2 norm sqrt(512), no PCA. No feature masking or gallery matching. The evaluator compares each output with its own clean target; the model sees only the current acquisition or corrupted query.

Run from repository root after extracting this folder under src/article_experiments:

```bash
S=src/article_experiments/cifar100_gallery_free_raw
python -u "$S/run_embeddings.py" calibrate --threads 4
python -u "$S/run_embeddings.py" prepare --threads 4
nice -n 15 python -u "$S/run_embeddings.py" tune --threads 4
nice -n 15 python -u "$S/run_embeddings_sweeps.py" run --threads 4
python -u "$S/run_embeddings_sweeps.py" report --threads 4
```

Calibration uses only development Identity reconstruction success to choose 30 pixel corruption conditions. Fixed success criterion: per-coordinate MSE <= 0.1 (relative L2 error <= sqrt(0.1) for normalized targets). This is a proposed tolerance, not a universal literature standard. Calibration stops if coverage fails. Do not select tolerance using test results. Report MSE alongside accuracy and forgetting (previous best binary success minus current success, clipped at zero). Identity returns the query unchanged; running mean stores 512 float32 values and an int64 count (2056 bytes).

All original 14 models plus running mean. EN variants use the original equations, with an identical expanded 75-point grid per variant: sigma [.05,.1,.2,.3,.6], novelty [.25,.5,1,2,4], gamma [0,.3,1.2]. Other tunable models retain 25-point grids. Each variant is tuned separately, ranked by accuracy then MSE, with three finalists evaluated on seeds 101–103. 653 logical tuning runs. EN-M and EN, and EN-MN and EN-N, are mathematically equivalent when all feature coordinates are observed; numerical differences are not evidence of a masking benefit. No fake feature masks or forced distinct parameters. EN-MN-NoHebb disables Hebbian updates. All variants remain in tables and sweeps.

Five final seeds 0–4; 5000 observations and 256 KiB reference; capacity, budget, unit and depth sweeps; 965 logical final runs, no transfer. Same seeds as previous embedding experiment, so this is a revised exploratory endpoint, not an untouched confirmatory test. New result root results/article/cifar100_embeddings_gallery_free_raw. Fresh calibration and caches required. Previous experiments untouched. Encoder weights excluded from associative storage, shared preprocessing. Install torch, torchvision, numpy, pandas, matplotlib. Synthetic smoke test passed for all 15 models; real dataset calibration and full numerical runs not tested here.
