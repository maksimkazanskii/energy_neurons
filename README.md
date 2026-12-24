# Energy Neurons: Learning with Adaptive Internal Energy Landscapes

Research code accompanying the manuscript *Energy Neurons: Learning with Adaptive Internal Energy Landscapes* by Maksim A. Kazanskii (Independent Researcher).

## Contents

- [Overview](#overview)
- [Selected results](#selected-results)
- [Getting started](#getting-started)
- [Datasets and preprocessing](#datasets-and-preprocessing)
- [Manuscript-to-code map](#manuscript-to-code-map)
- [Repository structure](#repository-structure)
- [Running experiments](#running-experiments)
- [Distributed memory figures and tables](#distributed-memory-figures-and-tables)
- [Reproducing the main manuscript](#reproducing-the-main-manuscript)
- [Reproducibility and scope](#reproducibility-and-scope)
- [Citation and contact](#citation-and-contact)
- [AI disclosure](#ai-disclosure)

## Overview

Energy Neurons are computational units with adaptive internal Gaussian energy landscapes. Local Hebbian plasticity modifies the landscape, novelty-driven allocation introduces new Gaussian components, and iterative state relaxation supports associative retrieval. In feedforward networks, the connections between neurons can be trained by backpropagation while their internal landscapes adapt through local plasticity.

The manuscript investigates three settings:

- **Individual associative memory:** attractor formation, structural and functional memory capacity, sequential memory acquisition without replay, and robustness to perturbations in synthetic and natural-image representation spaces.
- **Integration with backpropagation:** Two Spirals and Fashion-MNIST classification, including the effects of relaxation depth, energy coupling, local adaptation, and attractor organization.
- **Distributed continual associative memory:** retrieval of previously encountered Omniglot and CIFAR-100 images under fixed persistent storage budgets, with comparisons against other associative memory methods and an Identity baseline.

### Computational unit

An Energy Neuron stores Gaussian centers and strengths in its internal representation space. The centers jointly define an energy landscape rather than a collection of independently retrievable memory slots. An input initializes the internal state, which relaxes in the conditioned energy landscape. Autonomous relaxation can subsequently recover stable minima. Novel observations may allocate new components, while Hebbian reinforcement modifies the existing landscape. When the neuron is embedded in a feedforward network, its relaxed representation contributes to the scalar output and the inter-neuron connections are optimized through backpropagation.

The experiments distinguish the number of allocated components (structural capacity) from the number of detected stable attractors and successfully retrieved memories (functional capacity).

## Selected results

The following values summarize the manuscript's reported experiments; they are reference results, not outputs of tests run during installation.

| Experiment | Representative result |
| --- | --- |
| Synthetic sequential memory | Adaptive configuration retrieves all 50 memories at dimensions 32–512 with 50 allocated components, under the reference evaluation perturbation. |
| Natural-image representations | Adaptive single neuron retrieves all 50 sequentially introduced CIFAR-100 feature memories at the reference bandwidth and noise level. |
| Functional capacity | In the natural-feature bandwidth sweep, the number of detected attractors falls from 50 at bandwidth 0.24 to 4.2 ± 1.5 at bandwidth 0.32 despite retaining all 50 components. |
| Two Spirals | At width 6 and 32 relaxation steps, Fixed EN attains 85.24 ± 9.81% test accuracy versus 75.71 ± 8.89% for the MLP. |
| Fashion-MNIST | Local adaptation increases component count from 256 to 1,024 while reducing detected minima; classification accuracy remains comparable, with higher inference cost when relaxation is enabled. |

Distributed instance retrieval at 5,000 observations and 256 KiB (dataset-specific tuning, mean ± standard deviation over five seeds, each averaged over 30 corruption conditions):

| Method | Omniglot (%) | CIFAR-100 (%) |
| --- | ---: | ---: |
| Identity | 35.50 ± 0.20 | 38.83 ± 1.01 |
| Flexible Kernel Memory | 36.37 ± 0.23 | 38.83 ± 1.01 |
| EN-MN | 40.18 ± 0.32 | 39.13 ± 0.98 |
| EN-MN-NoHebb | **40.38 ± 0.32** | **39.26 ± 0.88** |

These are selected results from the full comparison. The advantages are dataset-dependent; the differences on CIFAR-100 are small, and the reported standard deviations alone do not establish statistical significance. The Identity baseline is especially important because retrieval uses an external clean-image evaluation gallery. The full manuscript reports all baselines, reconstruction errors, forgetting, transfer, and computational costs.

## Getting started

### Installation

Clone the repository and create an isolated Python environment. The supplied `requirements.txt` records 25 pinned packages from the experimental environment.

```bash
git clone https://github.com/maksimkazanskii/energy_neurons.git
cd energy_neurons
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The supplied dependency snapshot includes the following main scientific and machine learning packages:

| Package | Pinned version |
| --- | --- |
| NumPy | 2.5.4 |
| SciPy | 1.18.1 |
| pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| PyTorch | 2.15.0 |
| torchvision | 0.29.2 |
| seaborn | 0.13.2 |
| Pillow | 13.0.0 |

Use the same Python environment as the original experiments where possible (the local source tree contains Python 3.13 bytecode caches). The exact Python patch version should be recorded with the experimental environment. Platform-specific PyTorch wheels and accelerator support may differ. The dependency list is a recorded environment snapshot, not an independently tested cross-platform lockfile.

### Environment verification

```bash
python --version
python -m pip check
python -c "import numpy, scipy, pandas, matplotlib, torch, torchvision; print('Imports OK'); print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

Record the interpreter, package versions, machine, device, and thread settings used for timings or replication. For a replication run, it is useful to record the Git revision and actual installed environment alongside the generated results:

```bash
mkdir -p results/reproduction_metadata
git rev-parse HEAD > results/reproduction_metadata/git_commit.txt
python --version > results/reproduction_metadata/python_version.txt
python -m pip freeze > results/reproduction_metadata/packages.txt
```

### Data availability

The repository is intended to distribute the research code, not the datasets or generated experimental results. Obtain the datasets separately and regenerate the experimental outputs before running the corresponding analysis scripts. See the manuscript and experiment-specific configuration files for the exact settings.

To inspect the command-line options of an experiment:

```bash
python src/article_experiments/continual_learning/one_neuron_fixed_sigma_continual.py --help
```

## Datasets and preprocessing

| Dataset or input space | Experiment | Representation |
| --- | --- | --- |
| Synthetic target memories | Single-neuron capacity, sequential acquisition and robustness | Generated vectors of controlled dimensionality and separation |
| Two Spirals | Classification | Independently generated two-dimensional training and test samples |
| Fashion-MNIST | Classification and attractor organization | Flattened 28 × 28 grayscale images; 784 input coordinates |
| CIFAR-100 (natural features) | Single-neuron associative memory | Unit-normalized 2,048-dimensional features from a frozen ImageNet-pretrained ResNet-50 |
| Omniglot | Distributed associative memory | Resized 16 × 16 grayscale images; 256 coordinates |
| CIFAR-100 (pixels) | Distributed associative memory | Resized 16 × 16 RGB images; 768 coordinates |

For distributed memory, each flattened vector is rescaled to have Euclidean norm equal to the square root of its dimensionality. The image streams are sampled without replacement, with no class labels or task boundaries presented to the memory models. Development images used for tuning are excluded from final evaluation streams.

The two CIFAR-100 experiments use different input representations and different acquisition protocols. Their results should not be combined into a single performance comparison. Dataset download locations and pretrained weight availability are controlled by the corresponding experiment implementations; inspect their CLI options before running.

## Manuscript-to-code map

All paths below are relative to `src/article_experiments/`. The map follows the scientific experiments rather than figure and table numbers, which may change between manuscript versions.

| Manuscript experiment | Implementation | Analysis and visualization |
| --- | --- | --- |
| Core Energy Neuron | `core/one_neuron_adaptive_gaussian.py` | — |
| One-dimensional attractor formation | `1d_evolution/plot_1d_25_adaptive.py` | Same script |
| Two-dimensional capacity and Hebbian mixing | `2d_rho_evolution/run_rho_width_sweep.sh` | `2d_rho_evolution/stats_sweep.py`, `plot_energy_neurons_rho.py`, `2by2_plot.py` |
| Multidimensional capacity and bandwidth | `multidimensional/sigma_N_sweep.py`, `sigma_sweep.py` | `multidimensional/plot_multidimensional.py`, `plot_sigma_sweep.py`, `plot_sigma_adaptive.py` |
| Sequential synthetic memory acquisition | `continual_learning/one_neuron_fixed_sigma_continual.py`, `one_neuron_adaptive_sigma_continual.py` | `continual_learning/stats_table.py`, `plot_sigma_continual_comparison.py` |
| Attractor recovery, basin geometry and Hessian analysis | `continual_learning/basin_attraction_continual.py`, `hessian_continual_analysis.py` | `continual_learning/analyze_basin_results.py`, `analyze_hessian_results.py` |
| Robustness to heterogeneous noise | `hetero_robustness/heterogeneous_noise_core.py` | `hetero_robustness/plot_heterogeneous_noise.py`, `plot_heterogeneous_noise_v5.py` |
| Single-neuron memory in natural-image representation spaces | `cifar_100_single_neuron/cifar100_single_neuron_memory.py` | `cifar_100_single_neuron/plot_cifar_single_neuron_results.py` |
| Two Spirals classification and ablations | `spiral_pilot/spirals_multidimensional.py`, `spirals_alpha_sweep.py`, `spirals_hebb_dynamics.py` | `spiral_pilot/plot_spirals_ablations.py`, `plot_spirals_alpha.py`, `table_spirals_steps.py`, `table_spirals_alpha.py`, `table_spirals_multidimensional.py` |
| Fashion-MNIST classification and attractor ablations | `fashionmnist_fc/fashion_mnist_energy.py`, `fashion_mnist_energy_attractor_ablation.py`, `fashion_mnist_energy_robustness_alpha.py` | `fashionmnist_fc/plot_fashion_attractor_ablation.py`, `plot_fashion_robustness.py`, `table_fashion_alpha.py`, `table_fashion_steps.py`, `table_fashion_attractor_ablation.py` |
| Distributed memory: Omniglot | `omniglot_final/omniglot_final.py`, `run_omniglot_final.py`, `run_d4_full.sh` | `omniglot_final/analyze_omniglot_final.py` |
| Distributed memory: CIFAR-100 | `cifar100_final/cifar100_final.py`, `cifar100_new_baselines.py`, `run_cifar100_d4_full.sh` | `cifar100_final/analyze_cifar100_final.py` |
| Distributed memory comparisons, capacity, mechanisms and efficiency | `omniglot_final/`, `cifar100_final/` | `last_experiment_stats/` |

When several filenames appear in a cell, unqualified filenames are in the same directory as the first file.

## Repository structure

```text
src/
├── article_experiments/
│   ├── core/                       # Adaptive Gaussian Energy Neuron
│   ├── 1d_evolution/               # One-dimensional landscape evolution
│   ├── 2d_rho_evolution/           # Hebbian mixing and attractor capacity
│   ├── multidimensional/          # Dimensionality and bandwidth sweeps
│   ├── continual_learning/        # Sequential synthetic memory and geometry
│   ├── hetero_robustness/          # Heterogeneous noise experiments
│   ├── cifar_100_single_neuron/    # Single-neuron memory in ResNet-50 features
│   ├── spiral_pilot/               # Two Spirals classification
│   ├── fashionmnist_fc/            # Fashion-MNIST classification
│   ├── omniglot_final/             # Distributed memory on Omniglot
│   ├── cifar100_final/             # Distributed memory on CIFAR-100
│   ├── last_experiment_stats/     # Distributed memory tables and figures
│   ├── omniglot_legacy/            # Earlier Omniglot experiments
│   └── legacy/                    # Archived experiments
└── legacy/                         # Earlier prototypes
```

The experiment directories also contain analysis utilities and, in some cases, launch scripts and local README files. Archived implementations, backup files, and Python caches are not the primary entry points for the paper.

## Running experiments

### 1. Single-neuron associative memory

#### 1.1 Attractor formation, Hebbian mixing and dimensionality

The one-dimensional visualization is a direct illustration of attractor formation. The two-dimensional quantitative experiments vary memory load (5, 10, 20, and 40 patterns), Gaussian bandwidth (0.15, 0.18, 0.22, 0.26, 0.30), and Hebbian mixing (0, 0.5, 0.8, 0.9, 0.95, 0.975, 1). The multidimensional experiments vary dimensionality from 2 to 512 and examine memory loads of 10, 20, 40, and 80 at a fixed bandwidth of 0.3. A separate bandwidth sweep fixes the memory load at 20.

Inspect the launch scripts for these sweeps:

```bash
sed -n '1,200p' src/article_experiments/2d_rho_evolution/run_rho_width_sweep.sh
sed -n '1,200p' src/article_experiments/multidimensional/run_adaptive_memory_sweep.sh
```

Run the launchers with Bash after checking their local paths and sweep settings. Use the corresponding plotting and statistics scripts from the manuscript-to-code map after the sweep completes.

#### 1.2 Sequential synthetic memory

The synthetic sequential-memory experiment presents 50 memories in ten groups of five, with repeated presentations within each group but without replay of earlier groups. The following commands reproduce the configurations described in the existing launch scripts (including dimension 2, which is not included in the main manuscript's table).

**Fixed bandwidth and standard allocation**

```bash
python -u src/article_experiments/continual_learning/one_neuron_fixed_sigma_continual.py \
  --dims 2,4,8,16,32,64,128,256,512 \
  --tasks 10 --groups-per-task 5 --steps-per-pattern 1600 \
  --seeds 0,1,2,3,4 --rhos 0.95 \
  --sigma 0.20 --sigma-scaling fixed \
  --allocation-mode original --min-separation 0.68 \
  --out results/article/fixed_sigma_continual
```

**Dimension-adaptive bandwidth and noise-aware allocation**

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

**Aggregate results after both runs finish**

```bash
python src/article_experiments/continual_learning/stats_table.py \
  --fixed results/article/fixed_sigma_continual \
  --adaptive results/article/adaptive_sigma_continual \
  --out results/article/continual_table --task 10 --rho 0.95
```

The reference synthetic protocol uses a maximum of 361 Gaussian components, mixing coefficient 0.95, learning rate 0.035, and 8,000 noisy Hebbian updates per group. It measures retrieval after each stage using noisy cues at a relative perturbation of 0.2 times the median nearest-neighbor memory distance. The adaptive configuration changes both bandwidth and allocation threshold.

For attractor survival, basin recovery and robustness, inspect `basin_attraction_continual.py` and `analyze_basin_results.py`. For Hessian spectra at detected minima, use `hessian_continual_analysis.py` and `analyze_hessian_results.py`. Survival measures retention of previous retrieval states under the specified stability and displacement criteria; it is not a one-to-one count of distinct attractors.

Other launch scripts for single-neuron parameter sweeps:

- `2d_rho_evolution/run_rho_width_sweep.sh`
- `multidimensional/run_adaptive_memory_sweep.sh`
- `continual_learning/run_fixed_sigma_continual.sh`
- `continual_learning/run_adaptive_sigma_continual.sh`

#### 1.3 Natural-image representations

The natural-image single-neuron experiment uses unit-normalized, 2048-dimensional features extracted from CIFAR-100 images by a frozen, ImageNet-pretrained ResNet-50. It is separate from the distributed CIFAR-100 experiment, which operates on resized image pixels.

```bash
python src/article_experiments/cifar_100_single_neuron/cifar100_single_neuron_memory.py --help
python src/article_experiments/cifar_100_single_neuron/plot_cifar_single_neuron_results.py --help
```

The natural-feature experiments use 50 target memories, ten stages of five patterns, and initialize both fixed and adaptive configurations using the first five clean targets. Subsequent acquisition uses repeated noisy presentations without replay.

| Experiment | Gaussian bandwidth | Perturbation magnitude |
| --- | --- | --- |
| Sequential acquisition | 0.15 | 0.06 |
| Bandwidth sensitivity | 0.20, 0.24, 0.28, 0.32, 0.36, 0.40 | 0.06 |
| Noise sensitivity | 0.15 | 0.06, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.25, 1.50 |

In the noise sweep, increasing the perturbation magnitude also raises the novelty threshold. The evaluation uses 20 perturbed cues per memory at each stage, followed by conditioned and autonomous relaxation. A successful retrieval must correspond to the correct detected stable attractor under the manuscript's numerical criteria.

### 2. Integration with backpropagation

The Two Spirals experiments compare an MLP, networks with fixed Energy Neuron landscapes, and networks with locally adaptive landscapes. The Fashion-MNIST experiments examine classification accuracy, the organization of internal attractors, and computational cost.

```bash
python src/article_experiments/spiral_pilot/spirals_multidimensional.py --help
python src/article_experiments/fashionmnist_fc/fashion_mnist_energy.py --help
python src/article_experiments/fashionmnist_fc/fashion_mnist_energy_attractor_ablation.py --help
```

#### 2.1 Two Spirals

| Parameter | Reference setting |
| --- | --- |
| Training / test samples | 1,000 / 1,000, balanced across two classes |
| Data noise standard deviation | 0.08 |
| Hidden architecture | Two equal-width fully connected hidden layers |
| Widths | 4, 6, 8, 10 |
| Optimizer | Adam, learning rate 0.001 |
| Training | 500 epochs, batch size 64 |
| Reference local plasticity schedule | Warm-up through epoch 300; adaptation every 25 epochs |
| Plasticity parameters | Learning rate 0.0001, mixing 0.95, novelty coefficient 2 |
| Repetitions | 10 seeds for main comparisons |

The relaxation-depth, coupling-strength and schedule ablations vary these parameters independently as specified in the appendix. The main relaxation-depth comparisons use coupling strength 1. For the schedule experiment, width 6 and 32 relaxation steps are used, with warm-up durations of 25, 150, and 300 epochs and adaptation intervals of 1, 5, and 25 epochs.

For Two Spirals plotting and aggregation, see `spiral_pilot/plot_spirals_ablations.py`, the alpha and step table scripts, and the local [README](src/article_experiments/spiral_pilot/README.md).

#### 2.2 Fashion-MNIST

| Parameter | Reference setting |
| --- | --- |
| Architecture | 784 → 64 → 32 → 32 → 10 |
| Energy Neuron layers | Two layers of 32 units each |
| Training | 50 epochs, batch size 128, Adam with learning rate 0.001 |
| Initial Gaussian centers | 4 per neuron after five supervised warm-up epochs |
| Maximum centers | 16 per neuron |
| Default adaptation | After each epoch starting at epoch 10, using 1,000 training examples per phase |
| Coupling ablation | 0, 0.25, 0.5, 0.75, 1 at one relaxation step |
| Class-count and data-fraction ablations | Eight relaxation steps, coupling 0.25 |
| Data fractions for Hebbian adaptation | 10%, 20%, 40%, 80%, 100% |
| Class counts | 2, 4, 6, 8, 10 |
| Repetitions | 5 seeds |

The fraction ablation changes the pool available to Hebbian plasticity while preserving the number of local presentations per update. It does not reduce the supervised training dataset available to backpropagation. The class-count ablation uses nested class subsets. Landscape statistics and classification results should be compared at the reported best-validation checkpoint.

For Fashion-MNIST, use the `table_fashion_*.py` scripts for summary statistics and `plot_fashion_attractor_ablation.py` for the attractor ablations. These scripts require saved outputs of the corresponding training runs.

### 3. Distributed continual associative memory

The distributed experiments use unlabeled streams of resized Omniglot and CIFAR-100 images. They compare Energy Neurons and their variants against Identity, kNN, global and local RBF memories, global and local Hopfield memories, Flexible Kernel Memory, autoencoders, and autoencoders with replay.

The reference setting in the main manuscript uses 5,000 observations, a persistent memory budget of 256 KiB, 16 local memory units and eight Energy Neuron relaxation steps. Additional experiments vary stream size, storage budget, corruption severity, local memory unit count and relaxation depth. Hyperparameters for memory-based methods are selected on held-out development streams to maximize instance retrieval accuracy.

#### 3.1 Configurations and evaluation

| Parameter | Reference or sweep values |
| --- | --- |
| Stream length | 1,000; 2,000; 5,000; 10,000 (reference: 5,000) |
| Persistent storage | 64, 128, 256, 512 KiB (reference: 256 KiB) |
| Local units | 1, 4, 16, 64 (reference: 16) |
| EN relaxation depth | 1, 4, 8, 16, 32 (reference: 8) |
| Gaussian query noise standard deviation | 0, 0.5, 1, 1.5, 2, 3 |
| Mask probability | 0, 0.5, 0.75, 0.9, 0.95 |
| Corruption conditions | All 30 noise–mask combinations |
| Final evaluation | 5 random seeds |

The stream-length and storage sweeps retain the other reference settings. Each memory-based method is tuned independently on each dataset using two hyperparameters: 25 configurations are screened on one development seed, then the best three are evaluated across three development seeds. Mean instance retrieval accuracy is the tuning objective, with reconstruction MSE as the tie-breaker. Identity has no tunable parameters. For hyperparameter transfer, Omniglot settings are applied to CIFAR-100, while target observations and memory contents are acquired anew.

| Energy Neuron variant | Mask-aware distance | Activation normalization | Hebbian reinforcement |
| --- | :---: | :---: | :---: |
| EN | No | No | Yes |
| EN-M | Yes | No | Yes |
| EN-N | No | Yes | Yes |
| EN-MN | Yes | Yes | Yes |
| EN-MN-NoHebb | Yes | Yes | No |

Novelty-driven component allocation remains part of EN-MN-NoHebb; this variant disables Hebbian reinforcement rather than disabling memory acquisition.

#### 3.2 Execution order

The final distributed experiment scripts are organized as follows:

| Purpose | Omniglot (`omniglot_final/`) | CIFAR-100 (`cifar100_final/`) |
| --- | --- | --- |
| Implementation | `omniglot_final.py` | `cifar100_final.py`, `cifar100_new_baselines.py` |
| Experimental plans | `plan.py` | `plan.py` |
| Hyperparameter tuning | `tune_d4_full.py` | `tune_cifar100.py`, `tune_cifar100_new_baselines.py` |
| Full experiment launch | `run_d4_full.sh` | `run_cifar100_d4_full.sh` |
| Mechanistic ablations | `run_omniglot_d4_mechanism.sh` | `run_cifar100_d4_mechanism.sh` |
| CIFAR-100 hyperparameter transfer | — | `run_cifar100_d4_transfer.sh` |
| Python runners | `run_omniglot_final.py`, `run_omniglot_missing_energy.py` | `run_cifar100_final.py`, `run_cifar100_tuned_full.py` |
| Result analysis | `analyze_omniglot_final.py` | `analyze_cifar100_final.py` |

First inspect the final launcher settings:

```bash
sed -n '1,200p' src/article_experiments/omniglot_final/run_d4_full.sh
sed -n '1,200p' src/article_experiments/cifar100_final/run_cifar100_d4_full.sh
```

After adapting any machine-specific paths, select the tuning, full-run, mechanism, or transfer launcher appropriate for your experiment. Generate the tuned configurations before using any runner that expects their outputs. Run both datasets' reference and sweep experiments before creating the final cross-dataset figures and tables. Do not mix earlier tuning configurations or results with the final reference experiments.

Inspect these launch scripts before execution to check dataset locations, output directories, environment paths and the intended configuration. See also the [CIFAR-100 experiment README](src/article_experiments/cifar100_final_legacy/README.md).

The manuscript uses instance retrieval rather than classification accuracy in these experiments. Retrieval is evaluated by nearest-neighbor matching against a gallery of previously observed clean images. The gallery is used only during evaluation and is excluded from the persistent memory budget for all methods, including Identity.

#### 3.3 Storage and metrics

- **Persistent storage:** The byte budget counts stored memory components and the model-specific persistent state defined in the appendix. For distributed Gaussian memories, stored centers and strengths are 32-bit floats and each local unit includes a 64-bit allocation counter.
- **Instance retrieval accuracy:** Fraction of reconstructed queries matched to the correct previously encountered image, not its category.
- **Reconstruction MSE:** Mean squared difference between the reconstruction and clean query target, per coordinate.
- **Forgetting:** Loss relative to previous retrieval performance; increasing the gallery size can make the task harder even for non-learning methods. Low forgetting alone does not demonstrate good memory retention.
- **Acquisition time:** Time per incoming observation.
- **Evaluation time:** Time per query, including gallery matching and metric computation, not relaxation alone.

The clean gallery is not part of the stored memory of any compared algorithm. The measurements therefore assess associative reconstruction under a model storage budget with a common external evaluation procedure, not total system storage for standalone instance identification.

## Distributed memory figures and tables

After generating the experimental outputs, use the scripts in `src/article_experiments/last_experiment_stats/`:

| Script | Purpose |
| --- | --- |
| `plot_reference_memory_updated.py` | Updated reference comparisons and robustness plots |
| `plot_reference_memory.py` | Earlier reference comparison plotting utility |
| `plot_capacity_memory.py` | Retrieval, forgetting and storage capacity sweeps |
| `plot_mechanism_memory.py` | Effects of relaxation depth and the number of local memory units, including computational cost |
| `table_d4_full_5000.sh` | Reference retrieval, reconstruction and forgetting table for 5,000 observations |
| `table_efficiency_d4_full.sh` | Computational efficiency table |
| `table_mechanism_memory.py` | Mechanistic ablation statistics |

Inspect the plotting arguments and expected input directory structure before running these scripts. Use the final `d4_full` results for the main distributed-memory comparisons rather than the earlier `d4_legacy` results.

## Reproducing the main manuscript

The following map identifies the figures by their manuscript filenames and the principal analysis entry points. Output locations depend on each script's arguments and may differ from the manuscript's `figures/` directory.

| Main result | Figure file(s) in manuscript | Analysis source |
| --- | --- | --- |
| Single-neuron sequential acquisition, capacity and noise | `sequential_retrieval.png`, `bandwidth_capacity.png`, `noise_retrieval.png` | `cifar_100_single_neuron/plot_cifar_single_neuron_results.py` |
| Two Spirals accuracy and latency | `spirals_steps.png`, `spirals_latency.png` | `spiral_pilot/plot_spirals_ablations.py` |
| Fashion-MNIST class-count ablation | `fashion_class_count.png` | `fashionmnist_fc/plot_fashion_attractor_ablation.py` |
| Distributed memory Gaussian-noise robustness | `omniglot_noise.png`, `cifar100_noise.png` | `last_experiment_stats/plot_reference_memory_updated.py` |
| Distributed memory evaluation time | `mechanism_c_omniglot_steps_evaluation_ms.png` | `last_experiment_stats/plot_mechanism_memory.py` |

| Main table | Aggregation entry point |
| --- | --- |
| Sequential synthetic memory | `continual_learning/stats_table.py` plus basin robustness analysis for conditional noise tolerance |
| Fashion-MNIST classification and internal landscape counts | `fashionmnist_fc/table_fashion_alpha.py` |
| Distributed retrieval, reconstruction and forgetting | `last_experiment_stats/table_d4_full_5000.sh` |
| Distributed computational costs | `last_experiment_stats/table_efficiency_d4_full.sh` |

All analysis paths in these tables are relative to `src/article_experiments/`. Use the recorded run outputs and manuscript parameters, rather than relying on current script defaults. Plotting scripts generally require completed experiments or aggregated statistics.

### Suggested reproduction workflow

1. Install the pinned dependencies and record the actual Python version and hardware.
2. Obtain the datasets and pretrained weights where required; configure local paths.
3. Select the relevant experimental script or launcher using the manuscript-to-code map.
4. Check its arguments, seeds, budgets and other settings against the corresponding appendix.
5. Run a small preliminary configuration before launching the full sweeps.
6. Run the specified experiments and retain per-seed outputs, configuration files, checkpoints and logs where generated.
7. Generate the corresponding tables and plots from the saved results. Check that the number of completed seeds matches the intended count.
8. Compare the resulting statistics against the manuscript tables. Hardware-dependent timing measurements may differ even when the algorithm and hyperparameters are unchanged.

For publication, retain the exact code revision, dependency snapshot, run parameters, and per-seed results together. A separate permanent results archive can make the analyses reproducible without rerunning all training and memory sweeps; no archive identifier is asserted here.

## Reproducibility and scope

- The manuscript and appendices describe the experimental protocols, hyperparameters, evaluation metrics, and statistical aggregation.
- The fixed and adaptive sequential-memory configurations differ in both bandwidth and allocation threshold; their comparison is not an isolated bandwidth ablation.
- Retrieval accuracy, reconstruction error, attractor retention, and forgetting measure different aspects of memory performance and should not be treated as interchangeable.
- The experiments investigate associative memory and compatibility with gradient-based learning; they do not establish universal superiority over conventional neural networks or associative memory methods.
- The full parameter sweeps can be computationally expensive.

The dependency snapshot is included in `requirements.txt`. The directory map has been checked against the supplied source inventory and the protocols and reference values against the manuscript. Full command-line compatibility, installation on a clean machine, and end-to-end reproduction have not been independently verified. Local paths in launch scripts may require adjustment.

For licensing, refer to the repository's license terms, if provided. Citation of the manuscript does not substitute for compliance with the code and dataset licenses.

## Citation and contact

Please cite the accompanying manuscript if using this work. Publication metadata and a persistent paper link can be added when available.

```bibtex
@unpublished{kazanskiiEnergyNeurons,
  author = {Kazanskii, Maksim A.},
  title = {Energy Neurons: Learning with Adaptive Internal Energy Landscapes},
  note = {Manuscript}
}
```

**Maksim A. Kazanskii** — Independent Researcher  
Email: mkazanskii@gmail.com

## AI disclosure

This README was generated with the assistance of ChatGPT, based on the author-provided manuscript, source directory inventory, and dependency specification.
