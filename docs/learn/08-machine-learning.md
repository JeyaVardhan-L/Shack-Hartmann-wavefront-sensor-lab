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

## Part 2: predicting the turbulence (latency compensation)

Code: `shwfs_lab/ml/predictor.py`, tests `tests/test_predictor.py`, run
`python scripts/run_ml_predict.py`.

### Why predict
With 2 frames of latency the DM always applies a correction for a wavefront that has already
moved on. At 20 m/s the pattern travels 4 cm in 2 ms. If frozen flow holds, the future is
predictable: it is the present, shifted.

### Pseudo open loop
The sensor only sees the residual, so first rebuild the disturbance. With measured residual
$e_k=C\,s_k$ and command $u_k$ on the DM during that exposure,
$$t_k = e_k - P\,u_k,\qquad P = C D,$$
and the ideal command two frames later is $u=-t_{k+2}$. A predictor forecasts the **change**
$t_{k+2}-t_k$ from the last 4 values of $t$. Forecasting zero change is the "no prediction"
controller, which makes the comparison clean.

### The competitors
| name | what it is |
|---|---|
| integrator | the classical loop of lesson 07, gain tuned |
| no prediction | pseudo open loop, latest value |
| linear, all winds | one ridge regression over all actuators, trained on random winds |
| linear, this wind | the same, but refitted on data with the wind of the test case |
| linear conv | the CNN with its activations removed (one shared linear filter) |
| CNN predictor | 4 small convolutions on the actuator grid, trained on winds 5-25 m/s |

### Results (Strehl, mean over 3 unseen wind directions, $r_0$ = 12 cm, latency 2)
| wind, slope noise | 5 m/s, 0.02 px | 10, 0.02 | 20, 0.02 | 30, 0.02 | 20, 0.1 |
|---|---|---|---|---|---|
| integrator | 0.869 | 0.806 | 0.502 | 0.234 | 0.467 |
| no prediction | 0.868 | 0.791 | 0.562 | 0.363 | 0.534 |
| linear, all winds | 0.879 | 0.842 | 0.714 | 0.457 | 0.602 |
| linear, this wind | 0.857 | 0.803 | 0.782 | **0.802** | 0.661 |
| linear conv | 0.880 | 0.847 | 0.740 | 0.498 | 0.640 |
| CNN predictor | **0.885** | **0.866** | **0.828** | 0.653 | **0.712** |

![predictive control](../figures/08_predictive_control.png)

**Honest reading**
- At 5 m/s prediction hardly matters (0.87 vs 0.89): there is little servo lag to remove.
- At 20 m/s the CNN raises the Strehl from 0.50 (integrator) to 0.83.
- **At 30 m/s, outside the training range, the CNN loses clearly to the linear filter fitted for
  that wind** (0.65 vs 0.80). A network does not extrapolate to shifts it has not seen.
- The linear filter "for this wind" was given the true wind speed and direction for its training
  data. A real system would have to estimate them (lesson 06) or refit online. It was fitted on
  only 1000 frames, and at 5-10 m/s it is no better than the simpler options, probably for that
  reason.
- A single linear filter for all winds cannot be right: which neighbour to copy from depends on
  the wind direction. The test `test_linear_predictor_works_for_one_wind_but_not_for_all_winds`
  checks this. The CNN can infer the motion from the history and then act on it.
- Everything here is one frozen layer. Real atmospheres have several layers and boiling, which
  makes prediction harder. These numbers are an upper bound, and no network here was validated on
  real data.

### Exercises
1. Set `LATENCY = 4`. Which controllers degrade fastest?
2. Retrain the CNN with winds up to 35 m/s. What happens at 30 m/s, and at 5 m/s?
3. Simulate two layers with different winds (`layers=` in `frozen_flow_series`). Does "linear, this
   wind" still make sense?
