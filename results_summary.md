On the full 10,000-image MNIST test set, with 4,000 training images, 5,000 validation images and 10 seeds, HQNN-Parallel reached 98.46% test accuracy (95% CI 98.35–98.56%) under early stopping. Comparisons with each control, paired by seed and Holm-corrected; a verdict is stated only when the early-stopping and fixed-budget protocols agree:
- `cls_dense` is statistically equivalent within ±0.3 pp of HQNN-Parallel (+0.06 pp / +0.14 pp).
- `cls_matched` is statistically equivalent within ±0.3 pp of HQNN-Parallel (-0.08 pp / +0.04 pp).
- `cls_sin` is statistically equivalent within ±0.3 pp of HQNN-Parallel (+0.02 pp / +0.09 pp).
- `hqnn_frozen` is statistically equivalent within ±0.3 pp of HQNN-Parallel (+0.03 pp / -0.06 pp).
- `hqnn_noent` is statistically equivalent within ±0.3 pp of HQNN-Parallel (+0.10 pp / +0.12 pp).
- `hqnn_smallinit` is statistically equivalent within ±0.3 pp of HQNN-Parallel (-0.12 pp / -0.06 pp).
- `no_middle`: the verdict depends on the training protocol (early stopping: equivalent within ±0.3 pp; fixed budget: different (better than hqnn)), so no claim is made.

Parameters: HQNN-Parallel has 45,154 trainable parameters and `cls_dense` has 45,434, a whole-model ratio of 1.006. The PQC block is 0.40% of the HQNN's parameters, so the layer-level saving (460 vs 180 parameters) does not make the model meaningfully smaller.

Training budget: under early stopping the HQNN reached its best validation loss after 44.8 epochs on average, against 33.9 for `cls_dense` (paired Wilcoxon p = 0.0664). The fixed-budget protocol gives every model 50 epochs.

Single-run noise: a one-seed comparison on a 2,000-image test subset has a gap SD of 0.29 pp and puts the HQNN ahead of `cls_dense` in 38% of simulated runs.

Cost per training step relative to `cls_dense` on CUDA: classical (cls_matched): 0.6×; HQNN - torch simulator: 2.5×; HQNN - PennyLane default.qubit: 21.3×.

Full data: with 55,000 MNIST training images, HQNN-Parallel reached 99.39% (95% CI 99.29–99.50%, 5 seeds), against the 99.21% reported by Senokosov et al. (single run, different training protocol).

Low-data regime, mnist (≤4,000 images, both protocols agree): `hqnn_noent` at 1,000 images (+0.52 / +0.59 pp, different (better than hqnn)); `hqnn_noent` at 2,000 images (+0.26 / +0.34 pp, different (better than hqnn)); `no_middle` at 2,000 images (+0.42 / +0.47 pp, different (better than hqnn)).

Low-data regime, fashion: no control differs from HQNN-Parallel under both protocols at ≤4,000 images.

Low-data regime, cifar10 (≤4,000 images, both protocols agree): `no_middle` at 500 images (+1.66 / +2.69 pp, different (better than hqnn)); `hqnn_noent` at 1,000 images (+1.68 / +1.96 pp, different (better than hqnn)).

fashion: HQNN-Parallel reached 87.40% (95% CI 87.10–87.71%) at 4,000 training images. Robust verdicts: equivalent: `cls_dense`, `cls_sin`, `hqnn_frozen`; protocol-dependent: `cls_matched`, `hqnn_noent`, `hqnn_smallinit`, `no_middle`.

cifar10: HQNN-Parallel reached 56.34% (95% CI 55.76–56.93%) at 4,000 training images. Robust verdicts: inconclusive: `cls_dense`, `cls_matched`, `cls_sin`; protocol-dependent: `hqnn_frozen`, `hqnn_noent`, `hqnn_smallinit`, `no_middle`.

No single verdict holds on all 3 datasets.

No control is robustly worse than HQNN-Parallel on any dataset at 4,000 images. Exploratory pooled analysis across datasets (Section 11.2, added after the results were seen): `hqnn_noent` +0.51 / +0.70 margins (protocol-dependent); `hqnn_frozen` -0.08 / -0.49 margins (protocol-dependent); `hqnn_smallinit` -0.28 / -0.03 margins (equivalent within ±1 margin); `cls_dense` +0.17 / +0.40 margins (protocol-dependent); `cls_sin` +0.13 / +0.48 margins (protocol-dependent); `cls_matched` -0.51 / +0.31 margins (protocol-dependent); `no_middle` +0.51 / +0.65 margins (protocol-dependent).

All circuits were noiselessly simulated; the simulator was verified against PennyLane (outputs and gradients, max abs. error < 1e-8). No claims are made about hardware.