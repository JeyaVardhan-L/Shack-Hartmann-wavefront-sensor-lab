# 06 - Turbulence characterisation

Code: `shwfs_lab/characterize.py`. Tests: `tests/test_characterize.py`. Figure: `scripts/make_fig_m6.py`.
Part 2 (time-domain: wind, $\tau_0$, Greenwood frequency) code is in `shwfs_lab/temporal.py`, tests in `tests/test_temporal.py`, table from `scripts/make_table_m6.py`.

## What we want to know
From the SH-WFS time series, how strong is the turbulence? The headline numbers:

- $r_0$, the Fried parameter [m] (smaller = worse).
- **Seeing** (long-exposure FWHM): $\theta \approx 0.98\,\lambda/r_0$, in arcsec. For $r_0=10$ cm at 500 nm that is 1.0".
- $L_0$, the outer scale. It reduces the strength at low spatial frequency (mainly tilt). `seeing_fwhm_arcsec` also applies Tokovinin's von Karman reduction $\sqrt{1-2.18(r_0/L_0)^{0.356}}$.

## Method 1: r0 from Zernike variances
Noll: $\langle a_j^2\rangle = c_j (D/r_0)^{5/3}$. So measure the variance of each coefficient over time and invert (`r0_from_zernike`). Use the ratio of summed variances over modes $j\ge4$. Tip and tilt are skipped because they depend on $L_0$ and on telescope vibration. With a known (or estimated) $L_0$ the von Karman variances are used: `zernike_variance_vk` integrates $\int\Phi(f)\,|Q_j(f)|^2\,d^2f$ numerically and reproduces Noll's table to 0.3%.

Weak point: the coefficients come from the slopes through a truncated modal fit, so some high-order power is mis-assigned. We see **r0 over-estimated by about 4-7%**.

## Method 2: r0 from slope variance (the DIMM idea)
A Differential Image Motion Monitor measures the *difference* of image motion in two apertures. The difference is insensitive to telescope shake, and its variance depends only on $r_0$. For two apertures of diameter $d$ at separation $s$ (Sarazin and Roddier 1990), in angle units $\alpha = g\lambda/2\pi$:

$$
\sigma_l^2 = 2\lambda^2 r_0^{-5/3}\big[0.179\,d^{-1/3}-0.0968\,s^{-1/3}\big],\qquad
\sigma_t^2 = 2\lambda^2 r_0^{-5/3}\big[0.179\,d^{-1/3}-0.145\,s^{-1/3}\big].
$$

A SH-WFS is a DIMM with 200 apertures: every lenslet pair gives a sample (`differential_slope_variances`, `r0_dimm`). It over-estimates $r_0$ by about 10% in our simulator because the formula assumes round apertures and $L_0=\infty$.

**Our exact model.** Since the lenslets are square with pitch $d$, their mean gradient has transfer function $2\pi i f_x\,\mathrm{sinc}(f_xd)\,\mathrm{sinc}(f_yd)$, and so

$$
V(\mathbf s)=2\!\int\!\Phi(f)\,(2\pi f_x)^2\,\mathrm{sinc}^2(f_xd)\,\mathrm{sinc}^2(f_yd)\,\big[1-\cos(2\pi\mathbf f\!\cdot\!\mathbf s)\big]\,d^2f .
$$

`slope_difference_model` evaluates it numerically (von Karman PSD). Fitting $r_0^{-5/3}$ to the measured variances (`r0_l0_from_slopes`) is then accurate to about 1%.

![r0 estimators](../figures/06_r0_estimators.png)

| true r0 [m], L0 [m] | DIMM formula | slope-variance fit | Zernike variances |
|---|---|---|---|
| 0.06, 10 | 0.068 | 0.0603 | 0.0607 |
| 0.10, 25 | 0.112 | 0.1005 | 0.1067 |
| 0.15, inf | 0.165 | 0.1486 | 0.1544 |
| 0.10, 5 | 0.113 | 0.0986 | 0.0961 |

(80 independent noiseless screens, $D=1$ m, 16x16 lenslets; the fit and Zernike columns are given the true $L_0$.)

## Outer scale
`l0_from_zernike` matches the tip/tilt variance to the von Karman prediction for the measured $r_0$. With $L_0=25$ m and $D=1$ m tilt power is cut by half, so this works (it returned 20.6 m for a true 25 m; $>100$ m for $\infty$). Fitting $L_0$ from the differential slope variances alone does not work well: the data barely constrain it, although $r_0$ stays right whatever $L_0$ the fit picks. `characterize_static` therefore chains: $r_0$ (slopes, L0 free) $\rightarrow$ $L_0$ (tilt) $\rightarrow$ $r_0$ again with that $L_0$.

## Noise
White slope noise adds $2\sigma^2$ to every differential variance. `noise_var` removes it (the test uses 0.16 px of noise; without the correction $r_0$ is biased by more than 5%).

## Wind speed and direction (frozen flow)
Taylor's hypothesis says the slope pattern is carried by the wind. So the slope at lenslet $\mathbf x+\mathbf v\tau$ at time $t+\tau$ equals the slope at $\mathbf x$ at time $t$. The spatio-temporal cross-correlation

$$
C(\Delta,\tau)=\big\langle g(\mathbf x,t)\,g(\mathbf x+\Delta,\,t+\tau)\big\rangle
$$

peaks at $\Delta=\mathbf v\tau/d$ lenslets. `slope_crosscorr` computes it for offsets up to 4 lenslets, `wind_from_slopes` finds the peak (parabolas in x and y) for several lags and fits a straight line through the origin: displacement $=(v\,dt/d)\cdot$lag. Lags are chosen so the shift is 0.5 to 2.5 lenslets (a first pass estimates the speed). The direction is $\arctan(v_y/v_x)$ with x = columns, y = rows, 0 = +x. It needs no knowledge of $r_0$.

An independent check, `speed_from_temporal_slopes`, fits the temporal slope structure function $D_g(\tau)$ to the same Fourier model as above with separation $\mathbf v\tau$ (`slope_temporal_model`), given $r_0$, $L_0$ and the direction. It agrees with the correlation within about 6%.

## Coherence time and Greenwood frequency
$$
D_\varphi(\tau)=6.88\Big(\frac{v\tau}{r_0}\Big)^{5/3}=1\ \Rightarrow\ \tau_0=0.314\,\frac{r_0}{v},\qquad f_G=0.427\,\frac{v}{r_0}\ (f_G\tau_0=0.134).
$$
$\tau_0$ is how long the phase stays within 1 rad (a test checks that the simulator's temporal structure function equals 1 rad$^2$ at $\tau_0$ to within 12%). $f_G$ sets how fast the AO loop must be: the servo-lag error is about $(f_G/f_{3dB})^{5/3}$ rad$^2$, used in lesson 07. With several layers use $v_{\text{eff}}=(\sum w_iv_i^{5/3})^{3/5}$ (`effective_wind_speed`). Our estimators assume one layer: with two layers moving differently the correlation shows two peaks and the single-peak estimate returns something in between.

## Accuracy table (`python scripts/make_table_m6.py`)
One 400-frame (0.4 s at 1 kHz) series per row, 16x16 lenslets, $D=1$ m, 0.03 px of slope noise added (and subtracted in the variances):

| true r0 [m] | est r0 | true L0 | est L0 | seeing true / est ['] | v true / est [m/s] | dir true / est [deg] | tau0 true / est [ms] | f_G true / est [Hz] |
|---|---|---|---|---|---|---|---|---|
| 0.06 | 0.056 | 10.0 | 4 | 1.35 / 1.31 | 8.0 / 8.1 | 30 / 33 (+2.8) | 2.35 / 2.17 | 57 / 62 |
| 0.1 | 0.095 | 25.0 | 4 | 0.84 / 0.67 | 10.0 / 10.2 | 0 / 0 (-0.1) | 3.14 / 2.93 | 43 / 46 |
| 0.1 | 0.096 | 25.0 | 7 | 0.84 / 0.76 | 20.0 / 20.2 | 135 / 135 (0.0) | 1.57 / 1.49 | 85 / 90 |
| 0.15 | 0.152 | 50.0 | 6 | 0.57 / 0.42 | 5.0 / 4.8 | -90 / -90 (+0.4) | 9.42 / 9.83 | 14 / 14 |
| 0.08 | 0.076 | 15.0 | 5 | 1.03 / 0.95 | 15.0 / 15.2 | 60 / 60 (+0.1) | 1.67 / 1.56 | 80 / 86 |
| 0.12 | 0.118 | 25.0 | 39 | 0.69 / 0.73 | 30.0 / 30.1 | 200 / 201 (+1.3) | 1.26 / 1.23 | 107 / 109 |

Stated tolerances (also asserted in the tests): $r_0$ within about 7%, wind speed within 4%, direction within 3 degrees, $\tau_0$ within 7%, $f_G$ within 8%.

**What does not work well:** $L_0$ from a single 0.4 s record. The wind carries only 4-12 m of turbulence past the pupil, so there are few independent tilt samples, and the tilt variance estimate is poor (4-7 m instead of 25 m in four rows). A too-small $L_0$ also pulls the "seeing" down (0.67" vs 0.84"). Quote $r_0$ and wind from short records, but average tilt over many seconds or minutes before trusting $L_0$.

## Exercises
1. Run `differential_slope_variances` with `seps=(1,)`. Why is the formula less trustworthy at one-lenslet separation?
2. Make $L_0=5$ m and compare `r0_dimm` to the true $r_0$. By how much is it wrong, and why in that direction?
3. With real data you do not know $L_0$. How much does a wrong guess of $L_0$ change the fitted $r_0$? (Try `fit_l0=False` with $L_0=10$ vs 100 on the same data.)
