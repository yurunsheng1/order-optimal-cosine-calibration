# Order-Optimal Cosine Similarity Matrix Calibration

This repository contains **experiments for our method** in [*Order-Optimal Cosine Similarity Matrix Calibration*](https://arxiv.org/abs/2612.09837) by **Runsheng Yu and Changyi Ma**. We study how to recover pairwise cosine similarities when 80–95% of the feature entries are missing.

## Method

Algorithm 1 estimates the retention rate $\hat q$ as the fraction of observed entries. Given the cosine matrix $S^0$ of zero-filled observations, it rescales the off-diagonal entries and projects onto the set of correlation matrices.

$$
A=I+(S^0-I)/\hat q,\qquad
\widehat S=\arg\min_{H\succeq 0,\;\mathrm{diag}(H)=\mathbf 1}\|H-A\|_F^2.
$$

- [calibrate.py](calibrate.py) implements the matrix-input method with a dual BFGS solver for small problems.
- [factor.py](factor.py) implements the **10-step approximation** used in the 10,000-sample experiments. It uses the masked features to update a unit-row factor $F$ and returns the estimate as $FF^\top$.

### Try both implementations

Rows are samples. The mask has the same shape as the features, and each observed row must have a positive norm. Both methods work with NumPy alone.

```python
import numpy as np
from calibrate import calibrate
from factor import projection

rng = np.random.default_rng(958)
x = rng.standard_normal((64, 128))
mask = rng.random(x.shape) < 0.2
z = x * mask
z /= np.linalg.norm(z, axis=1, keepdims=True)

estimate, corrected, iterations, residual = calibrate(z @ z.T, mask)
f = projection(x, mask, steps=10)
approximation = f @ f.T
print(np.mean((estimate - approximation) ** 2))
```

## Centered data experiments

We evaluate 10,000 samples per dataset at 80%, 85%, 90% and 95% missingness. The target is the cosine matrix of the complete features after subtracting a feature-wise mean fitted on a separate reference set. Each method sees the same masks. We average squared errors across all off-diagonal entries and then across three masks.

**Mean MSE at 90% missingness**

Ours uses 10 projection steps throughout. See [Baselines](#baselines) for method references.

| Dataset | NOCAL | CYCLIC | SMCNN | Ours |
|---|---:|---:|---:|---:|
| KMNIST | 0.21280 | 0.15526 | 0.04287 | **0.01354** |
| UCI HAR | 0.17663 | 0.12734 | 0.04972 | **0.02795** |
| 20 Newsgroups | 0.26223 | 0.18840 | 0.04936 | **0.01928** |

![MSE and median elapsed time across missingness levels](results/centered_10steps.png)

The matrix panels show the first 200 samples, reordered together by clustering the complete-data similarities for display. The MSE under each panel uses all 10,000 samples for seed 958.

![Cosine matrices at 90% missingness](results/matrices_90.png)

[Absolute errors](results/matrix_errors_90.png) · [All missingness levels](results/matrices_10steps.png) · [144 trials](results/runs.csv) · [Summary](results/centered_10steps.csv) · [Matrix metrics](results/matrix_metrics.csv)

## Reproduce

Use Python 3.12 in a fresh environment. The tests and plots use the archived results and require no dataset downloads.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python figures.py
```

Download these files into `data/` or set `SCIKIT_LEARN_DATA` to their directory.

| File | Features and split |
|---|---|
| [kmnist-train-imgs.npz](https://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-train-imgs.npz) | 784 pixels per image. The final 5,000 shuffled images provide the reference mean. |
| [har.zip](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) | 561 sensor features. Combine both splits and reserve 299 shuffled windows for the mean. |
| [20news.tar.gz](https://ndownloader.figshare.com/files/5975967) | Fit TF-IDF and 512-dimensional truncated SVD on 5,000 held-out posts. Normalize nonzero document vectors and mask the embedding coordinates. |

We shuffle with seed 781 and take the first 10,000 eligible samples. For each retention rate, we sample independent feature masks with seeds 958, 959 and 960, resampling rows whose observed raw vector has zero norm.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py
python experiment.py --datasets kmnist --missing 90 --seeds 958 --output reproduced/example
python experiment.py --output reproduced/ours
python experiment.py --methods nocal ma50 --output reproduced/baselines
```

For Li's CYCLIC baseline, compile the included macOS Accelerate implementation. The other methods run without this library.

```sh
clang++ -O3 -std=c++17 -dynamiclib -framework Accelerate li_blocks.cpp -o li_blocks.dylib
python experiment.py --methods cyclic40 --output reproduced/cyclic
```

Each output directory receives a fresh `runs.csv`. A single dense float32 matrix occupies 400 MB. The full experiment keeps several arrays in memory. The recorded median times include centering, masking, estimation and dense output, excluding loading, preprocessing, mask generation, scoring and disk I/O. The original measurements used macOS on Apple Silicon with numerical library threads limited to one. CYCLIC uses parallel task dispatch. The ten-step runs were timed separately.

## Baselines

- **NOCAL** computes cosine on features observed in both samples, following [Li (2020, Section 4, p. 762)](https://proceedings.mlr.press/v129/li20b/li20b.pdf#page=10). Our implementation returns zero when the denominator vanishes.
- **CYCLIC** starts from NOCAL and applies the cyclic projection algorithm of [Li (2020)](https://proceedings.mlr.press/v129/li20b.html) for 40 randomized sweeps with partition size 100.
- **SMCNN** uses the nuclear norm formulation of [Ma et al. (2026)](https://doi.org/10.1109/TKDE.2026.3702548) with rank 50, regularization 0.001 and eight block Krylov steps.

## References

1. Wenye Li. [Scalable Calibration of Affinity Matrices from Incomplete Observations](https://proceedings.mlr.press/v129/li20b.html). *ACML*, 2020, pp. 753–768.
2. Changyi Ma, Runsheng Yu, Xiao Chen, Youzhi Zhang and Zhen Lei. [A Low-Rank Perspective on Similarity Matrix Completion](https://doi.org/10.1109/TKDE.2026.3702548). *IEEE TKDE*, 38(9), 2026, pp. 5581–5593.
