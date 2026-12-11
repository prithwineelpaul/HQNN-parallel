# HQNN-Parallel: a controlled reproduction and attribution study

Code, results and analysis for **"Attributing performance in hybrid quantum neural networks: a controlled
reproduction of HQNN-Parallel"** (P. Paul et al., manuscript in preparation).

HQNN-Parallel ([Senokosov et al., 2024](https://doi.org/10.1088/2632-2153/ad2aef)) reports 99.21 % test accuracy on
MNIST with four parallel 5-qubit variational circuits placed between a convolutional backbone and a linear classifier.
This repository tests whether that quantum block contributes anything that a matched classical block, or no block at
all, does not. Everything except the middle block is held fixed (backbone, data split, optimiser, batch order and
training budget), and the quantum block is compared with seven controls in **1,270 training runs** on MNIST,
Fashion-MNIST and CIFAR-10, plus **1,507 extension runs** (2,777 in total).

## Key findings

- **The headline accuracy is reproduced:** 99.39 % (95 % CI 99.29–99.50 %) on MNIST with 55,000 training images,
  5 seeds. Every control trained at that size reaches 99.39–99.42 %.
- **The quantum block adds nothing measurable.** With 4,000 training images every control is equivalent to it within
  ±0.3 pp on MNIST, and no control is less accurate than it under both training protocols on any dataset.
- **Entanglement does not help.** Removing every CNOT, or removing the quantum block entirely, gives a higher point
  estimate in all six dataset × protocol comparisons; with 20 seeds on CIFAR-10 both are significantly more accurate
  (+1.2 and +0.9 pp).
- **With little data the quantum block is behind:** on MNIST and CIFAR-10 the entanglement-free circuit and the
  no-middle-block model beat it by 0.3–2.7 pp under both protocols at 500–2,000 images (5 seeds).
- **The conclusions survive the obvious objections** (equal-budget hyperparameter search, 20 seeds, a 1.2 M-parameter
  backbone with augmentation, banks of 8–16 circuits or 8-qubit circuits, 6-layer and data re-uploading circuits):
  no control is ever less accurate than the HQNN under both protocols.
- **The trained block is close to an affine map** on the features it receives (R² 0.85–0.94), and its outputs are
  explained to R² > 0.99 by functions with at most pairwise interactions.
- **The parameter saving is negligible at model level:** the quantum block is 0.40 % of the model's parameters
  (whole-model ratio 1.006), and a training step costs 2.5–4.2× more with the fast simulator and 21–39× with
  PennyLane's `default.qubit` (two measurement sessions, see `results/timing.csv` and the notebook's Section 9).

## Middle-block controls

| Model | Middle block | Trainable params | Question |
|---|---|---|---|
| `hqnn` | 4 parallel 5-qubit PQCs (RX embedding, 3 strongly entangling layers, ⟨Y⟩ readout) | 180 | Reference |
| `hqnn_noent` | Same circuits, all CNOTs removed | 180 | Does entanglement matter? |
| `hqnn_frozen` | Same circuits, random weights, not trained | 0 | Does training the circuit matter? |
| `hqnn_smallinit` | Same circuits, angles initialised as 0.01·N(0,1) | 180 | Is it an initialisation artefact? |
| `cls_dense` | Linear(20→20) + BN + ReLU | 460 | Conventional classical counterpart |
| `cls_sin` | Linear(20→20) + sin | 420 | Does a bounded periodic activation suffice? |
| `cls_matched` | Per 5-feature chunk: scale, Linear(5→5), sin, scale + shift | 180 | Same chunking and parameter count |
| `no_middle` | Identity | 0 | Is any middle block needed? |

The notebook also evaluates **HQNN-Quanv** (the quanvolutional model from the same paper) against an
entanglement-free kernel, a frozen kernel and a classical 2×2 convolution with tanh.

## Study design

- **Paired seeds:** for a given seed every model sees the same training/validation split and mini-batch order.
  10 seeds per main comparison (20 for CIFAR-10 in the extensions), 5 per data-scaling point. The middle block is
  initialised before the backbone, so the shared layers' initial weights coincide only between models whose middle
  blocks draw the same random numbers.
- **Full test sets** (10,000 images), used once per run, never for model selection; 5,000 validation images per run.
- **Two training protocols:** early stopping (patience 10, cap 100 epochs) and an equal fixed budget (50 epochs,
  cosine schedule, final weights). A claim is reported only if both agree.
- **Statistics:** paired *t* and Wilcoxon tests with Holm correction, bootstrap CIs, equivalence tests (TOST) against
  margins fixed before the corresponding runs (MNIST ±0.3 pp, Fashion-MNIST ±0.5 pp, CIFAR-10 ±1.0 pp), per-seed
  exact McNemar tests. The rules are written in the notebook (Section 12); they were not registered with a third party.
- **Data scaling** from 500 to 55,000 training images (45,000 for CIFAR-10).
- **Verified simulator:** the circuits run on a batched PyTorch state-vector simulator (complex64 in training) that is
  checked against PennyLane `default.qubit` before any training; outputs and gradients agree to < 5 × 10⁻¹⁵ in
  double precision (`results/simulator_verification.csv`).

## Repository contents

```
HQNN_Parallel_Benchmark.ipynb   # the whole study: simulator, models, training, statistics, extensions, figures
requirements.txt
scripts/make_paper_figures.py   # Figures 2 and 3 of the paper from results/runs.csv
results/                        # outputs of the published run
  runs.csv                      # one row per training run of the main study (1,270 rows)
  config.json                   # exact configuration; fingerprint v3-21b5bf3d00
  summary_main.csv, tests_*.csv, cross_dataset_*.csv, pooled_*.csv, ...
  results_summary.md            # results text generated by the notebook from the statistics (main study)
  figures/                      # the notebook's figures, main study and extensions
```

The results of the extensions (hyperparameter search, 20-seed CIFAR-10, larger backbone, larger quantum blocks,
circuit designs, mechanism, shot and gate noise, margin sensitivity) are printed in the notebook's Section 11.3.

**Still to be added:** the parallel launcher `run_parallel_local.py`, the extension result tables written by the
notebook (`tests_tuned_*`, `tests_big_backbone_*`, `tests_quantum_scale.csv`, `tests_design__*`, `mechanism_*`,
`shot_noise.csv`, `gate_noise.csv`, `margin_sensitivity.csv`, `run_census.csv`, ...), and the Zenodo archive of
per-run test predictions and trained weights (**DOI to be added**).

## Requirements

- Python 3.10–3.13 and an NVIDIA GPU (the code also runs on CPU, but the full grid would be very slow).
- PyTorch with CUDA: install the build matching your driver from <https://pytorch.org/get-started/locally/>.
- Then: `pip install -r requirements.txt`

The published results were produced with Python 3.11.15, a PyTorch 2.12 development build (CUDA 12.8) and PennyLane
0.45.1 on an NVIDIA GeForce RTX 5060 Laptop GPU under Windows.

## Running

**1. Quick check (about two minutes, synthetic data, separate output folder):**

```bash
# Linux / macOS
HQNN_SMOKE_TEST=1 jupyter nbconvert --to notebook --execute HQNN_Parallel_Benchmark.ipynb --output smoke.ipynb
# Windows (PowerShell)
$env:HQNN_SMOKE_TEST=1; jupyter nbconvert --to notebook --execute HQNN_Parallel_Benchmark.ipynb --output smoke.ipynb
```

**2. Full study:** open the notebook and *Run All*. Runs are trained one after another in the notebook's kernel.

**3. Full study, parallel:** once `run_parallel_local.py` is in this folder, run

```bash
python run_parallel_local.py --workers 3
```

then open the notebook and *Run All*: finished runs are loaded from disk, not retrained. About 1 GB of GPU memory per
worker; 3–4 workers suit an 8 GB GPU.

**Optional environment variables:** `HQNN_DEVICE` (e.g. `cuda:1`), `HQNN_RESULTS_DIR`, `HQNN_DATA_ROOT`. The notebook
writes to `./hqnn_benchmark_results` by default; `results/` holds a copy of the published run's outputs.

Datasets (MNIST, Fashion-MNIST, CIFAR-10) are downloaded automatically through `torchvision`; no data are
redistributed in this repository.

## Reproducibility

- **Resumable:** every finished run is written to disk immediately; interrupting and re-running continues where it
  stopped. Runs with ≥ 16,000 training images also save per-epoch checkpoints and resume mid-run with identical
  results.
- **Configuration fingerprint:** each result row carries a hash of every setting that affects training, so results
  from different settings are never mixed.
- **Deterministic:** seeds fix the data split, initialisation and batch order on a given machine.
- **No hand-written results:** the notebook generates the results text from its statistics, following interpretation
  rules fixed before the results were seen. Every table in `results/` can be recomputed from `results/runs.csv`.

## Citation

If you use this code or these results, please cite:

```bibtex
@article{paul2026hqnnparallel,
  title   = {Attributing performance in hybrid quantum neural networks:
             a controlled reproduction of {HQNN-Parallel}},
  author  = {Paul, Prithwineel and others},
  journal = {to be added},
  year    = {2026}
}
```

and the original model:

```bibtex
@article{senokosov2024,
  title   = {Quantum machine learning for image classification},
  author  = {Senokosov, Arsenii and Sedykh, Alexandr and Sagingalieva, Asel and Kyriacou, Basil and Melnikov, Alexey},
  journal = {Machine Learning: Science and Technology},
  volume  = {5},
  pages   = {015040},
  year    = {2024},
  doi     = {10.1088/2632-2153/ad2aef}
}
```

## Licence

Code: MIT (see `LICENSE`). Results and figures: CC BY 4.0.

## Scope

All circuits are simulated; training is noiseless, and finite shots and depolarizing noise are applied only at
inference. The results make no claims about execution on quantum hardware, and concern this architecture at this
scale; they do not show that quantum layers are useless in general.
