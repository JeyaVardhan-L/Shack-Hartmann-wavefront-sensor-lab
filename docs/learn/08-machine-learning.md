# 08 — Machine learning for wavefront reconstruction

Code: `shwfs_lab/ml/` (`dataset.py`, `baselines.py`, `model.py`). PyTorch is optional:
`pip install -r requirements-ml.txt`. Run:

    python scripts/generate_dataset.py     # 8000 train + 1000 test frames into data/ (ignored by git)
    python scripts/run_ml_compare.py       # train the CNN and print the comparison

## Part 1: slopes to Zernike coefficients

### The learning problem
From one frame's slope map $s$ (noisy) estimate the first 20 Zernike coefficients $a$ (j = 2..21)
of the incoming wavefront. Each sample: an independent von Karman screen ($r_0$ = 10 cm, so
$D/r_0=10$), real spot images with photon and read noise, thresholded-CoG centroids. The photon
level is drawn log-uniformly from 30 to 3000 per lenslet.

Training minimises $\mathbb{E}\,\lVert \hat a - a\rVert^2$. Because the Zernikes are orthonormal
on the pupil, this is exactly the mean squared wavefront error of the 20-mode part.

### Why it is not obvious that ML should win
If slopes were $s = Da + n$ with Gaussian $a$ and $n$, the best possible estimator is **linear**
(the Wiener / MAP estimator)
$$\hat a = (D^\top C_n^{-1} D + C_a^{-1})^{-1} D^\top C_n^{-1} s .$$
So a fair contest needs two linear baselines:
1. the classical pseudo-inverse $\hat a = D^+ s$ (no statistics),
2. a **ridge regression fitted on the same training data**, one per photon bin. This is the
   empirical Wiener filter.

A network can only beat (2) where the problem is **non-linear**: at low light the centroider
produces outliers (noise peaks captured by the threshold), which no linear map can reject.

### Results (test set, 1000 new frames; error of the 20 coefficients, rad rms)
| photons / lenslet | ~42 | ~85 | ~173 | ~354 | ~707 | ~1732 | all |
|---|---|---|---|---|---|---|---|
| classical pinv | 4.745 | 1.767 | 0.784 | 0.761 | 0.730 | 0.729 | 2.109 |
| ridge (Wiener) | 3.102 | 1.690 | **0.299** | **0.250** | **0.230** | **0.232** | 1.415 |
| CNN (333k parameters) | **1.654** | **0.603** | 0.331 | 0.297 | 0.277 | 0.274 | **0.743** |

Doing nothing gives 5.13 rad.

![ML vs linear](../figures/08_ml_vs_linear.png)

**Honest reading**
- Below ~100 photons the CNN is much better (about half to a third of the ridge error). That is
  the non-linear outlier rejection.
- Above ~150 photons the **ridge regression is better than the CNN** (0.23 vs 0.27). The problem
  is then nearly linear and Gaussian, and 8000 examples do not let the network reach the exact
  linear solution. If your light level is always high, do not use a network.
- The classical pseudo-inverse plateaus at 0.73 even with plenty of light. It ignores the
  modes above 21, which alias into the estimates; both data-driven methods learn that statistically.
- **Speed (CPU):** a matrix multiply takes about 8 microseconds per frame; the CNN about 1.3 ms in
  PyTorch with batch size 1. At a 1 kHz frame rate the CNN as written is too slow for a real loop.
  It would need a smaller net, a compiled runtime or a GPU/FPGA.
- Limits of this experiment: one $r_0$, one pupil, no misalignment, training and test from the
  same simulator. A net trained at $D/r_0=10$ should not be trusted at a very different $r_0$.

### Exercises
1. Train on half the data. Which region of the curve gets worse first?
2. Remove the photon-level input channel. Where does the CNN lose, and why?
3. Test the trained network on screens with `r0=0.2`. Compare with a ridge trained at 0.1 m.
