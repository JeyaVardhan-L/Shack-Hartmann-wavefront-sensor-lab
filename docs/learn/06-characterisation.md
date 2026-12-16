# 06 - Turbulence characterisation

Code: `shwfs_lab/characterize.py`. Tests: `tests/test_characterize.py`. Figure: `scripts/make_fig_m6.py`.
(This lesson is finished in the next chunk with $\tau_0$, Greenwood frequency and wind.)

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

## Exercises
1. Run `differential_slope_variances` with `seps=(1,)`. Why is the formula less trustworthy at one-lenslet separation?
2. Make $L_0=5$ m and compare `r0_dimm` to the true $r_0$. By how much is it wrong, and why in that direction?
3. With real data you do not know $L_0$. How much does a wrong guess of $L_0$ change the fitted $r_0$? (Try `fit_l0=False` with $L_0=10$ vs 100 on the same data.)
