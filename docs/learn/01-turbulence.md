# 01 - Simulating turbulence

Code: `shwfs_lab/turbulence.py`. Tests: `tests/test_turbulence.py`. Figures: `scripts/make_fig_m1.py`.

## Physics in simple words
Kolmogorov said: in turbulent air, big eddies break into smaller eddies, and the energy cascades down. That gives a power law. The wavefront phase $\varphi(\mathbf{x})$ [rad] seen at the telescope is a random field with a known statistic, the **structure function**: how different is the phase at two points a distance $r$ apart?

$$
D_\varphi(r) = \langle [\varphi(\mathbf{x}+\mathbf{r})-\varphi(\mathbf{x})]^2\rangle = 6.88\left(\frac{r}{r_0}\right)^{5/3}.
$$

$r_0$ (the **Fried parameter**, a few cm to 20 cm at 500 nm) is the distance over which the phase differs by about 1 rad. A telescope of diameter $D \gg r_0$ sees $(D/r_0)^2$ independent patches and is blurred to $\sim\lambda/r_0$ instead of $\lambda/D$. Seeing is $\approx 0.98\,\lambda/r_0$.

The same law in Fourier space is the **power spectrum** (phase PSD, $f$ in cycles/m)

$$
\Phi_\varphi(f) = 0.0229\, r_0^{-5/3}\left(f^2 + \frac{1}{L_0^2}\right)^{-11/6}.
$$

With $L_0=\infty$ this is Kolmogorov. A finite **outer scale** $L_0$ (von Karman) flattens the spectrum at low $f$; the biggest eddies cannot be bigger than $L_0$ (tens of metres). That reduces tilt. Variance over a circular aperture, piston removed (Noll 1976):

$$
\sigma^2 = 1.0299\,(D/r_0)^{5/3}\ \text{rad}^2 .
$$

## How the code works
1. `phase_psd` evaluates $\Phi_\varphi$.
2. `_fft_part`: draw complex Gaussian numbers $c_k$, scale by $\sqrt{\Phi(f_k)}\,\Delta f$, inverse FFT. The real part is one screen. This is the **FFT method**.
3. Problem: the FFT grid has spacing $\Delta f = 1/(N\delta)$, so it has no power below that, and Kolmogorov has *lots* of power there. A plain FFT screen has far too little tilt and curvature (the structure function is 30-70% low at 1 m lags in our check).
4. Fix, `_low_frequency_part` (the "subharmonics" idea of Lane et al.): add a few sinusoids whose frequencies lie below the grid, in nested 3x3 cells down to $\Delta f/3^{10}$. In our version each cell's variance is the PSD integrated over the cell, and the frequency inside the cell is drawn at random weighted by the PSD, because the PSD is so steep there that using the cell centre biases $D(r)$.
5. `frozen_flow_series`: **Taylor's frozen flow**. The pattern is not changing, it is carried by the wind: $\varphi(\mathbf{x},t)=\varphi_0(\mathbf{x}-\mathbf{v}t)$. We generate one big screen and slide a window across it with cubic-spline interpolation. Optional layers: each has a weight $w$ and its own wind; a layer has $r_0^{(\ell)} = r_0 w^{-3/5}$ so that $\sum_\ell r_0^{(\ell)-5/3} = r_0^{-5/3}$.

![Phase screens](../figures/01_phase_screens.png)

## Checks against theory (all in the tests)
- Structure function within 10% of $6.88(r/r_0)^{5/3}$ for lags 8 cm to 1.3 m (the plot shows about 3%).
- von Karman structure function against a numerical integral of the PSD.
- Piston-removed aperture variance against $1.0299(D/r_0)^{5/3}$.
- Frozen flow: integer-pixel shifts are exact; temporal structure function $D_t(\tau)=D(v\tau)$.

![Structure function](../figures/01_structure_function.png)
![Temporal](../figures/01_temporal_structure.png)

## Exercises
1. Run `phase_screen(..., subharmonics=False)` and plot the structure function. At which lag does it start to fail, and why?
2. For $r_0=10$ cm, $L_0=25$ m, compare `structure_function_theory` for $r=1$ m and $r=10$ m with the Kolmogorov value. How much does $L_0$ reduce them?
3. $r_0$ scales as $\lambda^{6/5}$ (`r0_at_wavelength`). If $r_0=10$ cm at 500 nm, what is it at 1.55 $\mu$m, the telecom wavelength? Is a 1 m telescope still turbulence-limited?
