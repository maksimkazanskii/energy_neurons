# Energy Neurons: Combining Hebbian Plasticity and Backpropagation

Research code accompanying the manuscript *Energy Neurons: Combining Hebbian Plasticity and Backpropagation* by Maksim Kazanskii.

## Contents

- [Overview](#overview)
- [Getting started](#getting-started)
- [Manuscript-to-code map](#manuscript-to-code-map)
- [Code structure](#code-structure)
- [Reproducibility](#reproducibility)
- [Scope and limitations](#scope-and-limitations)
- [Citation and contact](#citation-and-contact)

## Overview

Energy Neurons are computational units with adaptive internal Gaussian energy landscapes. Local Hebbian plasticity modifies component strengths, novelty-driven allocation introduces new components, and state relaxation supports associative retrieval. The architecture allows these units to participate in networks trained by backpropagation.

The experiments investigate attractor formation, associative memory capacity, sequential memory acquisition without replay, neural network integration, and robustness to input corruption. Distributed memory experiments on Omniglot and CIFAR-100 examine retrieval under constrained storage budgets.

## Getting started

Run commands from the repository root. The following creates an isolated Python environment and installs the dependencies identified in the available single-neuron and continual-memory analysis scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas matplotlib
```

This is a partial environment setup, not a pinned dependency specification for the entire repository. The image-based and neural network experiments may require additional packages and dataset preparation.

To inspect the options of a single-neuron experiment without starting training:

```bash
python src/article_experiments/1d_evolution/plot_1d_25_adaptive.py --help
```

### Example: continual associative memory

The commands below are adapted from the experiment launch scripts, with machine-specific paths removed. They use ten tasks, five memories per task, and five random seeds. The launch scripts include dimension 2 in addition to the dimensions 4–512 reported in the manuscript.

**Fixed bandwidth and standard allocation:**

```bash
python -u src/article_experiments/continual_learning/one_neuron_fixed_sigma_continual.py \
  --dims 2,4,8,16,32,64,128,256,512 \
  --tasks 10 --groups-per-task 5 --steps-per-pattern 1600 \
  --seeds 0,1,2,3,4 --rhos 0.95 \
  --sigma 0.20 --sigma-scaling fixed \
  --allocation-mode original --min-separation 0.68 \
  --out results/article/fixed_sigma_continual
```

**Adaptive bandwidth and noise-aware allocation:**

```bash
python -u src/article_experiments/continual_learning/one_neuron_adaptive_sigma_continual.py \
  --dims 2,4,8,16,32,64,128,256,512 \
  --tasks 10 --groups-per-task 5 --steps-per-pattern 1600 \
  --seeds 0,1,2,3,4 --rhos 0.95 \
  --sigma 0.20 --sigma-reference-dim 2 \
  --sigma-scaling capped --sigma-cap 0.60 \
  --allocation-mode noise-aware --noise-factor 1.5 \
  --min-separation 0.68 \
  --out results/article/adaptive_sigma_continual
```

**Summary statistics (after both experiments finish):**

```bash
python src/article_experiments/continual_learning/stats_table.py \
  --fixed results/article/fixed_sigma_continual \
  --adaptive results/article/adaptive_sigma_continual \
  --out results/article/continual_table --task 10 --rho 0.95
```

These commands are based on the source and launch scripts; end-to-end execution in a clean environment has not been verified. The full sweeps can be computationally expensive.

## Manuscript-to-code map

Paths in this table are relative to `src/article_experiments/`. The map identifies relevant code by experiment rather than final figure or table number, which may change during manuscript revision.

| Manuscript experiment | Main scripts or directory |
|---|---|
| One-dimensional attractor formation | `1d_evolution/plot_1d_25_adaptive.py` |
| Two-dimensional capacity and Hebbian mixing | `2d_rho_evolution/` |
| Multidimensional capacity and bandwidth | `multidimensional/sigma_N_sweep.py`, `sigma_sweep.py` (same directory) |
| Sequential associative memory | `continual_learning/one_neuron_fixed_sigma_continual.py`, `one_neuron_adaptive_sigma_continual.py` (same directory) |
| Basin attraction and robustness | `continual_learning/basin_attraction_continual.py`, `analyze_basin_results.py` (same directory) |
| Hessian geometry | `continual_learning/hessian_continual_analysis.py`, `analyze_hessian_results.py` (same directory) |
| Two Spirals | `spiral_pilot/` |
| Fashion-MNIST | `fashionmnist_fc/` |
| Distributed associative memory | `omniglot_final/`, `cifar100_final/` |
| Distributed memory comparisons and figures | `last_experiment_stats/` |

The single-neuron experiment on natural image representations is not mapped here because no non-archival implementation was present in the supplied directory inventory.

## Code structure

The paths below are relative to `src/article_experiments/`. The directory contains experimental implementations, configuration plans, analysis scripts, and plotting utilities. Only files outside archival directories are listed below.

### `core/`

| File | Description |
|---|---|
| `one_neuron_adaptive_gaussian.py` | Core adaptive Gaussian Energy Neuron implementation. |

### `1d_evolution/`

| File | Description |
|---|---|
| `plot_1d_25_adaptive.py` | One-dimensional energy landscape evolution across memory loads and basis budgets. |

### `2d_rho_evolution/`

| File | Description |
|---|---|
| `2by2_plot.py` | Comparative two-dimensional landscape plots. |
| `plot_energy_neurons_rho.py` | Attractor visualizations across Hebbian mixing coefficients. |
| `stats_sweep.py` | Statistical analysis of the two-dimensional parameter sweep. |

### `multidimensional/`

| File | Description |
|---|---|
| `sigma_N_sweep.py` | Memory-load and dimensionality experiments. |
| `sigma_sweep.py` | Gaussian bandwidth sensitivity experiments. |
| `plot_multidimensional.py` | Multidimensional memory experiment plots. |
| `plot_sigma_adaptive.py` | Adaptive bandwidth experiment plots. |
| `plot_sigma_sweep.py` | Bandwidth sweep plots. |

### `continual_learning/`

| File | Description |
|---|---|
| `one_neuron_fixed_sigma_continual.py` | Sequential memory acquisition with fixed bandwidth and standard allocation. |
| `one_neuron_adaptive_sigma_continual.py` | Sequential memory acquisition with dimension-adaptive bandwidth and noise-aware allocation. |
| `basin_attraction_continual.py` | Autonomous attractor recovery under perturbations after sequential learning. |
| `analyze_basin_results.py` | Aggregates basin recovery and conditional robustness statistics. |
| `hessian_continual_analysis.py` | Computes Hessian spectra at detected stable minima. |
| `analyze_hessian_results.py` | Aggregates Hessian eigenvalue and condition number statistics. |
| `plot_sigma_continual_comparison.py` | Plots comparisons between fixed and adaptive configurations. |
| `stats_table.py` | Summarizes retrieval, attractor survival, displacement, and cue retention. |

### `spiral_pilot/`

| File | Description |
|---|---|
| `spirals_multidimensional.py` | Two Spirals classification with multidimensional Energy Neurons. |
| `spirals_alpha_sweep.py` | Experiments varying the contribution of state relaxation. |
| `spirals_hebb_dynamics.py` | Experiments examining Hebbian learning dynamics. |
| `plot_spiral_architechture.py` | Network architecture visualization. |
| `plot_spirals_alpha.py` | Relaxation contribution experiment plots. |
| `plot_spirals_dataset.py` | Two Spirals dataset visualization. |
| `table_spirals_alpha.py` | Summary tables for relaxation contribution experiments. |
| `table_spirals_multidimensional.py` | Summary tables for multidimensional classification experiments. |

### `fashionmnist_fc/`

| File | Description |
|---|---|
| `fashion_mnist_energy.py` | Fully connected Fashion-MNIST classification experiments. |
| `fashion_mnist_energy_attractor_ablation.py` | Ablation experiments examining internal attractors. |
| `fashion_mnist_energy_robustness_alpha.py` | Robustness experiments varying the contribution of relaxation. |
| `plot_fashion_robustness.py` | Classification robustness plots. |
| `table_fashion_attractor_ablation.py` | Summary tables for attractor ablations. |

### `hetero_robustness/`

| File | Description |
|---|---|
| `heterogeneous_noise_core.py` | Implementation of heterogeneous noise experiments. |
| `plot_heterogeneous_noise.py` | Heterogeneous noise experiment plots. |

### `omniglot_final/`

| File | Description |
|---|---|
| `omniglot_final.py` | Distributed associative memory experiments on Omniglot. |
| `plan.py` | Experimental configurations and parameter sweeps. |
| `run_omniglot_final.py` | Experimental suite runner. |
| `tune.py` | Hyperparameter tuning. |
| `analyze_omniglot_final.py` | Analysis of experimental results. |

### `cifar100_final/`

| File | Description |
|---|---|
| `cifar100_final.py` | Distributed associative memory experiments on CIFAR-100. |
| `plan.py` | Experimental configurations and parameter sweeps. |
| `run_cifar100_final.py` | Experimental suite runner. |
| `run_cifar100_tuned_full.py` | Full experiments using tuned hyperparameters. |
| `tune_cifar100.py` | Hyperparameter tuning. |
| `analyze_cifar100_final.py` | Analysis of experimental results. |

### `last_experiment_stats/`

| File | Description |
|---|---|
| `plot_capacity_memory.py` | Distributed memory capacity plots. |
| `plot_mechanism_memory.py` | Mechanistic experiment plots. |
| `plot_reference_memory.py` | Reference configuration and baseline comparison plots. |

## Reproducibility

The accompanying manuscript describes the experimental protocols, hyperparameters, evaluation metrics, and numerical procedures. For the distributed memory experiments, the `plan.py` files define experimental configurations, while the corresponding runner and analysis scripts provide entry points for execution and result processing.

The continual-memory scripts expose random seeds, model parameters, and output directories through command-line arguments. Their summary analysis uses per-run results; the manuscript describes the aggregation and evaluation conventions.

The fixed and adaptive configurations differ in both Gaussian bandwidth and allocation threshold. Their comparison should not be interpreted as an isolated bandwidth ablation.

For image-based experiments, consult the corresponding implementations and manuscript for preprocessing, representation construction, corruption settings, and storage budgets. A complete dataset setup guide, pinned environment, and verified end-to-end reproduction protocol are not yet provided. The file inventory is a navigation guide; descriptions of scripts not inspected directly are provisional.

## Scope and limitations

The experiments investigate the capabilities and limitations of internal neuronal associative memory and its compatibility with gradient-based optimization. They do not establish universal superiority over conventional neural networks or associative memory methods. The continual associative memory experiments use fixed input representations; retention under representations changing through backpropagation remains an open question. Internal memory and iterative relaxation also introduce storage and computational costs.

## Citation and contact

If using this work, please cite the accompanying manuscript. Publication metadata and a persistent paper link can be added when available.

```bibtex
@unpublished{kazanskiiEnergyNeurons,
  author = {Kazanskii, Maksim},
  title = {Energy Neurons: Combining Hebbian Plasticity and Backpropagation},
  note = {Manuscript}
}
```

Maksim Kazanskii. *Energy Neurons: Combining Hebbian Plasticity and Backpropagation*. Manuscript.

Independent Researcher — mkazanskii@gmail.com
