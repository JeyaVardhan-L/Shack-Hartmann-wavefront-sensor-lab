# 04 - Centroiding: finding where each spot is

Code: `shwfs_lab/centroid.py`. Tests: `tests/test_centroid.py`. Benchmark: `python scripts/run_benchmarks.py centroid`.

## The job
Each lenslet gives a small image $I(x,y)$ (16x16 pixels here). We need the spot position to a small fraction of a pixel, because a slope of $0.05$ px is already a visible wavefront error. Noise and background make that hard. Four methods:

| method | idea | cost |
|--------|------|------|
| `cog` | $\hat x=\sum x I/\sum I$ | cheapest |
| `thresholded_cog` | subtract a threshold $T$, clip at 0, then CoG | cheapest |
| `weighted_cog` | $\hat x=\sum x\,w I/\sum w I$, $w$ a Gaussian re-centred on the estimate, iterated | 8x CoG |
| `correlation` | cross-correlate with a template spot, find the peak | 100x CoG |

Correlation is done as in the code: $C(s)=\sum_k \overline{T_k} I_k e^{2\pi i k s/N}$ (FFTs), integer peak first, then a fine direct-DFT evaluation of $C$ near the peak (0.05 px grid) and a parabola.

## What goes wrong
- **Plain CoG is bad at low light.** Every pixel carries read noise, and far pixels add large lever arms. When the signal is weak, $\sum I$ can even be close to zero or negative. In the benchmark plain CoG has an RMS error above 1 px below ~100 photons.
- **Window truncation and gain.** The window is finite, sinc$^2$ tails are cut, so CoG and thresholded CoG do not return exactly the true shift: their *gain* (measured px per true px) is 0.94 for CoG and 1.12 for thresholded CoG. It also depends on the sign of the shift (the even-sized window is not symmetric: 8 px left of the centre, 7 right). `optical_gain` measures it, and the tests show a gain correction removes most of the error but not all.
- **Reference.** Edge lenslets are partly lit and their spots are lopsided, so their reference centroid is not $N/2$. `reference_centroids` + `shifts` measure it with the same method.

## Results (benchmark, 1500 random shifts in $\pm0.5$ px)
![Centroid error](../figures/04_centroid_error.png)

RMS error in pixels, `photons per lenslet`:

| read noise / background | method | 50 | 200 | 1000 | 10000 |
|---|---|---|---|---|---|
| 1 e-, 0 | cog | 4.96 | 0.43 | 0.097 | 0.024 |
| | thresholded | 0.26 | 0.092 | 0.046 | 0.023 |
| | weighted | 0.16 | 0.064 | 0.026 | 0.008 |
| | correlation | 0.16 | 0.071 | 0.031 | 0.010 |
| 5 e-, 3 e-/px | cog | 207 | 6.7 | 0.42 | 0.047 |
| | thresholded | 1.6 | 0.36 | 0.069 | 0.023 |
| | weighted | 12.7 | 0.15 | 0.038 | 0.009 |
| | correlation | 0.66 | 0.11 | 0.035 | 0.010 |

Runtime for one 16x16-lenslet frame (numpy, one laptop core): CoG 0.6 ms, thresholded 0.6 ms, weighted 5 ms, correlation 60 ms.

Take-aways:
- Above ~1000 photons everything except plain CoG is good. Weighted CoG is the most accurate, because noise far from the spot is suppressed.
- At low flux in noisy conditions, the weighted CoG can *fail badly* (12.7 px at 50 photons): its weight follows a noisy estimate. Correlation, which uses the known spot shape, is the most robust but costs about 10x weighted CoG.
- Thresholded CoG is a good cheap default but plateaus at ~0.023 px because of its gain error (this is a bias, not noise).
- For a closed loop at 1 kHz the 60 ms correlation (pure Python/numpy loop) is too slow; a vectorised or compiled version would be needed.

## Exercises
1. In `thresholded_cog`, vary `frac` from 0.02 to 0.5 at 200 photons. Which value minimises the error? Why does a high threshold hurt?
2. Add a Gaussian-fit centroider (fit $\exp(-r^2/2\sigma^2)$ by least squares). Where does it land in the table?
3. Put a shift of 3 px on a lenslet. Which methods still work? What would happen in a real sensor?
