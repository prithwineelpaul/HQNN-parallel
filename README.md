[README.md](https://github.com/user-attachments/files/34230949/README.md)
# HQNN-parallel
Controlled reproduction of HQNN-Parallel (Senokosov et al., 2024): the quantum block is compared with 7 matched controls over 1,420 paired-seed runs on MNIST, Fashion-MNIST and CIFAR-10, with equivalence tests, two training protocols and a PennyLane-verified fast simulator.
# HQNN-Parallel: a controlled reproduction and attribution study

Code, results and analysis for **"Attributing Performance in Hybrid Quantum Neural Networks: A Controlled
Reproduction of HQNN-Parallel"**.

HQNN-Parallel ([Senokosov et al., 2024](https://doi.org/10.1088/2632-2153/ad2aef)) reports 99.21% test accuracy on
MNIST with four parallel 5-qubit variational circuits placed between a convolutional backbone and a linear classifier.
This repository tests whether that quantum block contributes anything a matched classical block does not. Everything
except the middle block is held fixed — backbone, data, optimiser, batch order and training budget — and the quantum
block is compared with seven controls over **1,420 training runs** on MNIST, Fashion-MNIST and CIFAR-10.

## Key findings

- **The headline accuracy is reproduced:** 99.39% (95% CI 99.29–99.50%) on MNIST with 55,000 training images, 5 seeds.
- **The quantum block adds nothing measurable.** At 4,000 training images it is statistically equivalent to every
  classical control on MNIST (±0.3 pp), and no control is worse than it under both training protocols on any dataset.
- **Entanglement does not help.** Removing every CNOT, or removing the quantum block entirely, gives a higher point
  estimate in all six dataset × protocol comparisons.
- **With little data the quantum block hurts:** on MNIST and CIFAR-10 the entanglement-free circuit and the
  no-middle-block model beat it by 0.3–2.7 pp under both protocols.
- **The parameter saving is negligible at model level:** the quantum block is 0.40% of the model's parameters
  (whole-model ratio 1.006), and a training step costs 2.5–3.6× more with a fast simulator, 21–29× with PennyLane's
  `default.qubit`.

## Middle-block controls

| Model | Middle block | Trainable params | Question |
|---|---|---|---|
| `hqnn` | 4 parallel 5-qubit PQCs (RX embedding, 3 strongly entangling layers, ⟨Y⟩ readout) | 180 | Reference |
| `hqnn_noent` | Same circuits, all CNOTs removed | 180 | Does entanglement matter? |
| `hqnn_frozen` | Same circuits, random weights, not trained | 0 | Does training the circuit matter? |
| `hqnn_smallinit` | Same circuits, angles initialised as 0.01·N(0,1) | 180 | Is it an initialisation artefact? |
| `cls_dense` | Linear(20→20) + BN + ReLU | 460 | Original classical counterpart |
| `cls_sin` | Linear(20→20) + sin | 420 | Does a bounded periodic activation suffice? |
| `cls_matched` | Per 5-feature chunk: scale, Linear(5→5), sin, scale + shift | 180 | Same chunking and parameter count |
| `no_middle` | Identity | 0 | Is any middle block needed? |

The notebook also evaluates **HQNN-Quanv** (the quanvolutional model from the same paper) against an
entanglement-free kernel, a frozen kernel and a matched classical convolution.

## Study design

- **Paired seeds:** for a given seed every model sees the same data split, initialisation order and batch order.
  10 seeds per main comparison, 5 per data-scaling point.
- **Full test sets** (10,000 images), used once per run, never for model selection; 5,000 validation images per run.
- **Two training protocols:** early stopping (patience 10, cap 100 epochs) and an equal fixed budget (50 epochs,
  cosine schedule, final weights). A claim is reported only if both agree.
- **Statistics:** paired *t* and Wilcoxon tests with Holm correction, bootstrap CIs, equivalence tests (TOST) against
  margins fixed before the results (MNIST ±0.3 pp, Fashion-MNIST ±0.5 pp, CIFAR-10 ±1.0 pp), per-seed exact McNemar.
- **Data scaling** from 500 to 55,000 training images (45,000 for CIFAR-10).
- **Verified simulator:** circuits run on a batched PyTorch statevector simulator that is checked against PennyLane
  `default.qubit` before any training — outputs and gradients agree to < 5 × 10⁻¹⁵.

## Repository contents

```
HQNN_Parallel_Benchmark.ipynb   # the whole study: simulator, models, training, statistics, figures
run_parallel_local.py           # optional: trains the grid in several processes on one GPU (3–4× faster)
requirements.txt
results/                        # outputs of the published run
  runs.csv                      # one row per training run (1,420 rows)
  config.json                   # exact configuration and its fingerprint
  tests_*.csv, cross_dataset_*.csv, pooled_*.csv, ...
  figures/                      # every figure in the paper
```

Per-run test predictions and trained weights for all 1,420 runs are archived on Zenodo: **[DOI to be added]**.

## Requirements

- Python 3.10–3.13 and an NVIDIA GPU (the code also runs on CPU, but the full grid would be very slow).
- PyTorch with CUDA: install the build matching your driver from <https://pytorch.org/get-started/locally/>.
- Then: `pip install -r requirements.txt`

The published results were produced with Python 3.11, PyTorch 2.12 (CUDA 12.8), PennyLane 0.45.1, on an NVIDIA
GeForce RTX 5060 Laptop GPU under Windows.

## Running

**1. Quick check (about two minutes, synthetic data, separate output folder):**

```bash
# Linux / macOS
HQNN_SMOKE_TEST=1 jupyter nbconvert --to notebook --execute HQNN_Parallel_Benchmark.ipynb --output smoke.ipynb
# Windows (PowerShell)
$env:HQNN_SMOKE_TEST=1; jupyter nbconvert --to notebook --execute HQNN_Parallel_Benchmark.ipynb --output smoke.ipynb
```

**2. Full study, sequential:** open the notebook and *Run All*.

**3. Full study, parallel (recommended):**

```bash
python run_parallel_local.py --workers 3
```

then open the notebook and *Run All*: finished runs are loaded from disk, not retrained. About 1 GB of GPU memory per
worker; 3–4 workers suit an 8 GB GPU.

**Optional environment variables:** `HQNN_DEVICE` (e.g. `cuda:1`), `HQNN_RESULTS_DIR`, `HQNN_DATA_ROOT`.

Datasets (MNIST, Fashion-MNIST, CIFAR-10) are downloaded automatically through `torchvision`; no data are
redistributed in this repository.

## Reproducibility

- **Resumable:** every finished run is written to disk immediately; interrupting and re-running continues where it
  stopped. Runs with ≥ 16,000 training images also save per-epoch checkpoints and resume mid-run with identical
  results.
- **Configuration fingerprint:** each result row carries a hash of every setting that affects training, so results
  from different settings are never mixed.
- **Deterministic:** seeds fix the data split, initialisation and batch order; repeated runs reproduced earlier results
  exactly.
- **No hand-written results:** the notebook generates the results text (`results_summary.md`) from its statistics,
  following interpretation rules fixed before the results were seen.

## Citation

If you use this code or these results, please cite:

```bibtex
@article{paul2026hqnnparallel,
  title   = {Attributing Performance in Hybrid Quantum Neural Networks:
             A Controlled Reproduction of {HQNN-Parallel}},
  author  = {Paul and others},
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

Code: MIT. Results and figures: CC BY 4.0. *(Adjust if your institution requires otherwise.)*

## Scope

All circuits are simulated noiselessly. The results make no claims about execution on quantum hardware, and concern
this architecture at this scale; they do not show that quantum layers are useless in general.
