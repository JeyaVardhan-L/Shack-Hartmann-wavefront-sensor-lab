# 03 - The SH-WFS forward model

Code: `shwfs_lab/wfs.py`. Tests: `tests/test_wfs.py`. Figure: `scripts/make_fig_m3.py`.

## What the sensor does physically
Put the wavefront on a grid. The microlens array cuts it into $n\times n$ patches, one per lenslet. Each lenslet focuses its patch. In the focal plane the light distribution is the squared magnitude of the Fourier transform of the field in the patch (Fraunhofer diffraction):

$$
I(\mathbf{u}) = \Big|\sum_{\mathbf{x}\in\text{patch}} A(\mathbf{x})\,e^{i\varphi(\mathbf{x})}\,e^{-2\pi i\,\mathbf{u}\cdot\mathbf{x}/N}\Big|^2 .
$$

So we do one small FFT per lenslet. $A$ is the pupil mask (1 inside the round aperture), $\varphi$ is the phase in rad.

![Spot field](../figures/03_spot_field.png)

## Sampling choices (and why)
- Each lenslet patch has `npx` = `pix_per_subap / oversample` phase samples (default 8). The pupil grid is therefore $16\times8=128$ pixels across.
- We zero-pad to $N=$ `pix_per_subap` = 16 samples. The detector pixel then spans $\lambda/(\text{oversample}\cdot d)$ in angle, so a diffraction-limited spot (width $\lambda/d$) is 2 pixels wide, which is Nyquist sampling.
- The diffraction-limited spot lands on pixel $(N/2, N/2)$. This is the **reference position**.
- Edge lenslets lit less than 50% are dropped (`valid` mask). Partly lit ones are kept, with proportionally less light. Their spots are lopsided, which is a real effect.

## The slope-shift relation
A pure tilt $\varphi = g\,x$ puts $g\,d/2\pi$ extra cycles across the lenslet, and the padded FFT has `oversample` bins per cycle, so

$$
\Delta u = g\,\frac{\text{oversample}\cdot d}{2\pi}\quad\text{pixels},
\qquad\text{i.e. } g = \frac{2\pi\,\Delta u}{\text{oversample}\cdot d}\ \text{[rad/m]}.
$$

This is the one conversion used everywhere: `geom.gradient_to_shift`. All later slopes are mean wavefront gradients $g$ in rad/m (or spot shifts in pixels).

## Noise
`add_noise` takes the ideal image (in photons) and applies Poisson photon noise (signal plus `background`), then Gaussian read noise. Flux per lenslet is `photons_per_subap` times the lit fraction.

## What the tests check
- Flat wavefront: fully lit spots sit exactly at the reference.
- A tilt of an integer number of pixels is an *exact* circular shift of the image.
- A fractional tilt: the peak (found by a fine direct DFT, no centroiding) moves by exactly the expected value, identical in all lenslets (to 0.01 px).
- With turbulence, the centre of gravity of each spot follows the true mean gradient (slope 1 within 8%, correlation > 0.98).
- Noise statistics: mean flux, Poisson plus read-noise variance.

## An important finding
The plain centre of gravity of a shifted spot comes out about 13% **low** (0.52 px for a true 0.60 px shift). The sinc$^2$ tails of a square aperture are cut by the finite window, and CoG weights everything with its distance. This is a *measurement* bias, not a model bug: it is why lesson 04 compares centroiding methods.

## Exercises
1. Change `oversample` to 4 (and `pix_per_subap` to 32). How does the CoG bias for a 0.6 px shift change? Why?
2. Make a tilt so large the spot leaves the window. What does the CoG report? This is the *dynamic range* limit of an SH-WFS.
3. Compute `geom.gradient_to_shift` by hand for D = 1 m, 16 lenslets, oversample 2.
