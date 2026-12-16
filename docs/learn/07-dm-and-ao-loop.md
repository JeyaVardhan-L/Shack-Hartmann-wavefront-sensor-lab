# 07 - Deformable mirror and the closed AO loop

Code: `shwfs_lab/dm.py` (part 1), `ao_loop.py` and `metrics.py` (part 2). Tests: `tests/test_dm.py`, `tests/test_ao_loop.py`. Demo: `python scripts/run_ao_loop.py`.

## Part 1: the deformable mirror

### What it is
A thin mirror surface pushed by a grid of actuators. Move one actuator by $z$ and the surface moves by $z$ at that point and a bit around it. That bump is the **influence function**. We use a Gaussian that reaches a fixed fraction (the *coupling*, here 0.15, typical for MEMS) of its peak at the neighbouring actuator:

$$
f(r)=c^{(r/p)^2},\qquad f(0)=1,\quad f(p)=c .
$$

The surface is $\sum_k u_k\,\text{stroke}\;f(\mathbf x-\mathbf x_k)$.

![DM basics](../figures/07_dm_basics.png)

### Units: stroke
Commands are in **stroke units**: $u=1$ means the actuator moves its full stroke (here 2 $\mu$m of surface). Light reflects, so a surface move $z$ changes the phase by

$$
\Delta\varphi = \frac{4\pi z}{\lambda}\quad\Rightarrow\quad \text{phase\_per\_stroke}=\frac{4\pi\cdot 2\,\mu\text{m}}{0.5\,\mu\text{m}}\approx 50\ \text{rad}.
$$

So a wavefront of about 10 rad peak needs commands near $\pm0.2$. `dm_phase` clips commands to $[-1,1]$ (saturation) and counts the saturated actuators. The conjugate (negative) of the reconstructed wavefront becomes the actuator map.

### Layout
Actuators sit at the lenslet corners (Fried geometry): $17\times17$ grid, pitch $d=D/16$. We keep those within $D/2+d$ of the centre (249): one ring *outside* the pupil. This ring is not decoration. Without it the DM cannot produce the slopes at the pupil edge; with 0.5 pitch of margin the residual after correcting a smooth wavefront was 0.86 rad, with 1 pitch it was 0.10 rad.

### Fitting error
Even a perfect sensor cannot make the DM follow every wiggle smaller than the actuator pitch. For Kolmogorov turbulence the leftover is

$$
\sigma^2_{\text{fit}}=\mu\,(d/r_0)^{5/3},\qquad \mu\approx0.2\text{-}0.35\ \text{for Gaussian influence}.
$$

We measure $\mu\approx0.24$ (right plot: the simulated points follow the $5/3$ law, and sit slightly above Noll's residual for removing as many Zernikes as there are actuators, since actuators are less efficient than orthogonal modes). The tests assert the $5/3$ scaling between $r_0=0.1$ and $0.2$ m within 15% and $\mu$ in 0.2-0.45.

![DM fit example](../figures/07_dm_fit_example.png)

### From slopes to commands
Real systems calibrate by **poking** each actuator and recording the slopes: that is `slope_response` (matrix $G$, 416 slopes by 249 actuators). The command matrix is its regularised pseudo-inverse (`command_matrix`, same SVD code as lesson 05), and the commands for a measured slope vector $s$ are $u=-C\,s$. The tests check: (1) recovered surfaces match to 10%, (2) one-shot correction of a 5 rad RMS smooth wavefront leaves under 10% of it.

Piston and waffle commands make no slopes, so the pseudo-inverse sets them to zero. That is wanted: they cannot be seen, so they must not be driven.

### Exercises
1. Change the coupling to 0.05 and 0.3. How does the fitting coefficient $\mu$ change? Which makes the flat-command ripple worse?
2. Remove the outer ring of actuators (`margin=0`) and repeat the correction of a Zernike wavefront. Where does the residual live?
3. What stroke do you need so that the 3-sigma peak of turbulence with $D/r_0=10$ (tip/tilt included, $\sigma^2\approx1.03(D/r_0)^{5/3}$) fits within $\pm1$? Hint: surface stroke is half the wavefront in metres.

## Part 2: closing the loop

### One frame
1. residual $r_k=\varphi_k+\varphi_{DM}(u_{\text{applied}})$,
2. the WFS measures its slopes $s_k$ (`sensor="geometric"` = exact mean gradients plus white noise, fast; `sensor="spots"` = full spot images and thresholded CoG),
3. leaky integrator: $u\leftarrow \ell\,u-g\,C\,s_k$, clipped to the stroke (anti-windup),
4. the DM applies $u$ **`latency` frames later**. `latency=1` is the best possible (before the next exposure); `2` models read-out and computation as one extra frame.

An integrator is used because the sensor sees only the *residual*: the command must accumulate. The leak $\ell<1$ slowly forgets unobservable drift.

### Loop theory, checked in the tests
With a static aberration $e_k$ (controllable part) and $\ell=1$:

- latency 1: $e_{k+1}=(1-g)\,e_k$, so the error shrinks by exactly $(1-g)$ per frame (test: ratio 0.5 within 8% at $g=0.5$);
- latency 2: $e_{k+1}=e_k-g\,e_{k-1}$, stable only for $g<1$ (test: $g=0.8$ converges, $g=1.3$ blows up until the stroke saturates);
- leak: steady state $e_\infty/e_0=(1-\ell)/(1-\ell+g)$ (test: matches within 12%).

### Results (r0 = 12 cm at 500 nm, wind 10 m/s, 1 kHz, 16x16 lenslets, 249 actuators)
![time series](../figures/07_loop_timeseries.png)

| | residual RMS | Strehl (PSF peak) |
|---|---|---|
| open loop | 374 nm | 0.09 |
| closed loop, gain 0.5, latency 2 | 43 nm | 0.75 (Marechal $e^{-\sigma^2}$: 0.745) |

Metrics (`metrics.py`): `residual_rms_nm`, `strehl_marechal`, and `strehl_psf` (the PSF is an FFT of the pupil field, 4x padded, normalised by the diffraction-limited peak). The tests confirm the two Strehl definitions agree for small errors.

![gain and wind sweep](../figures/07_gain_wind_sweep.png)

Closed-loop residual RMS in nm (latency 2, 200 frames, first 40 skipped):

| wind [m/s] \ gain | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| 5 | 77.7 | 49.5 | 39.7 | 32.8 | **30.7** | 33.1 |
| 10 | 118.1 | 75.9 | 58.8 | 44.3 | 38.9 | **38.8** |
| 20 | 147.9 | 111.5 | 92.4 | 74.3 | **70.7** | 98.9 |
| 30 | 178.6 | 142.4 | 122.4 | 103.6 | **101.9** | 132.3 |

Open loop is 463 nm in this run. Reading it:
- There is an **optimal gain** (0.7-0.9 here): too low and the loop cannot follow the turbulence, too high and the delay makes it ring (gain 0.9 is worse than 0.7 at 20 and 30 m/s).
- Faster wind leaves a larger residual: the **servo-lag** error. Subtracting the wind-0 floor (fitting + sensor noise, 828 nm$^2$), the temporal variance is 246, 1140, 4697, 9932 nm$^2$ at 5, 10, 20, 30 m/s. Greenwood theory predicts $\propto v^{5/3}$; we see a steeper rise between 5 and 20 m/s (4.1-4.6x per doubling instead of 3.2x) and about the predicted slope from 20 to 30. The simplified floor subtraction and the loop's rejection curve (not a pure power of $v$) explain part of this; we do not claim a clean match.
- The loop's job is also to beat the Greenwood frequency: $f_G$ is 18, 36, 71, 107 Hz for these winds, while the 1 kHz loop with 2 frames of lag has a 3 dB bandwidth of only about 50-100 Hz. The ratio $(f_G/f_{3dB})^{5/3}$ (`servo_lag_variance`) is the rule of thumb.

### GIF
`docs/figures/07_ao_loop.gif` shows turbulence, the residual after the DM, and the uncorrected and corrected PSF over 60 ms (frames 40-100 of the run).

![AO loop](../figures/07_ao_loop.gif)

### Exercises
1. Set `latency=1` and repeat the gain sweep. Where is the optimum gain now, and why?
2. Add `slope_noise_px=0.2`. How does the optimum gain move, and what is the reason (hint: noise is also integrated)?
3. Use `sensor="spots"` with `photons_per_subap=100`. How low can the light go before the loop is worse than open loop?
