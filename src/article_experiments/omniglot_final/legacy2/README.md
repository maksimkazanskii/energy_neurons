# Appendix D only — reference MSE experiment v2

Unzip into src/article_experiments/omniglot_final/ alongside the previous files. Keep the d4_v2 folder intact. Use your existing Python environment (Python 3.10+, numpy, torch, torchvision). From the energy_neurons project root run

    python src/article_experiments/omniglot_final/d4_v2/verify.py
    python -u src/article_experiments/omniglot_final/d4_v2/experiment.py both --dataset omniglot --threads 4

Alternative modes: tune (development only), final (requires saved selection), smoke (synthetic). Optional --models energy energy_m energy_n energy_mn energy_mn_nohebb for a subset. Subsets produce subset_summary.csv. Full runs produce summary.csv with MSE and identification accuracy as a fraction plus sample standard deviations across five evaluation seeds. Per-seed files under test/ contain the 30 conditions. Output root results/temp/d4/omniglot/d4_v2/fp/. Independent of old files. Use --out with a new parent if changing protocol. Cached completed CSVs are reused on restart. Do not run simultaneous writers in the same folder. Original raw inverted cache cache/omniglot_raw_16x16.pt, background then evaluation order, is reused. Optional --dataset cifar100 uses 16x16 CHW training images, verify layout before historical comparisons.

## Design

Reference checkpoint N=1000 only, 256 KiB, 16 local units, T=8. No capacity, transfer or forgetting analysis. Ignore placeholder forgetting at a single checkpoint. Query seconds include scoring. Models get the same 500 queries and 30 conditions. The gallery is used for scoring only.

13 tunable models each search 40 parameter pairs, retaining the previous 25. Identity is unchanged. See GRIDS in experiment.py. Stage 1 uses seed 101. Stage 2 retains the old grid's three leading pairs under the active implementation and adds up to three further candidates with distinct stage-1 score pairs. Rank by MSE across 101,102,103, then accuracy for exact ties. Per-model rankings and selections are JSON. This retains v1 finalists for unchanged algorithms given identical stage-one scores. It cannot guarantee test improvement. The original paper's parameters outside v1 are not imported. Final seeds 0–4 are the same streams used previously, so disclose exploratory retuning. Use untouched streams for independent confirmation.

## EN changes
Default fp fixes the allocation RMS distance at 0.5 (= reference novelty multiplier 5/3 times reference sigma .3) independently of bandwidth. For each block compute log activations l_j=log(w_j)-D_j/(2 sigma^2 p), and mu=sum softmax(l)_j c_j. Set S=sum exp(l) for raw activations, S=1 for normalized. On observed coordinates use
    z_next = (S mu + gamma sigma^2 p q)/(S + gamma sigma^2 p).
On missing coordinates use mu. Compute the blend in log space. With gamma=0 both activation variants have the same fixed-point map for a given distance rule. Do not interpret that equality as evidence against normalization in the earlier finite-step solver. Mask-aware updates are an extension without a general energy descent guarantee. Same solver in acquisition and reconstruction. NoHebb retains unit weights.

Controls --solver fixed and --solver scaled retain the previous coupled allocation threshold and previous solver behavior in separate output folders. Comparing fp with fixed changes two aspects (solver and allocation). These are separate experimental protocols, not a third search dimension. Declare the primary solver before test evaluation.
