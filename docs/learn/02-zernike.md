# 02 - Zernike polynomials

Code: `shwfs_lab/zernike.py`. Tests: `tests/test_zernike.py`. Figures: `scripts/make_fig_m2.py`.

## Why Zernikes?
A wavefront over a round pupil is a 2D function. We want a few numbers that describe it. Zernike polynomials are the natural basis for a **circle**: they are orthogonal over the unit disk, and the first few match things opticians know:

| j | name | what it does to the image |
|---|------|---------------------------|
| 1 | piston | nothing (a constant delay) |
| 2, 3 | tip, tilt | the image moves |
| 4 | defocus | the image is out of focus |
| 5, 6 | astigmatism | the star turns into a line |
| 7, 8 | coma | a comet-like tail |
| 9, 10 | trefoil | three-lobed blur |
| 11 | spherical | halo |

![Zernike gallery](../figures/02_zernike_gallery.png)

## The equations
Each mode has a radial order $n$ and an azimuthal frequency $m$ ($0\le m\le n$, $n-m$ even). The **Noll index** $j$ is one number that counts modes order by order, even $j$ = cosine, odd $j$ = sine:

$$
Z_j = \begin{cases}
\sqrt{n+1}\,R_n^0(\rho) & m=0\\
\sqrt{2(n+1)}\,R_n^m(\rho)\cos m\theta & m\neq0,\ j\ \text{even}\\
\sqrt{2(n+1)}\,R_n^m(\rho)\sin m\theta & m\neq0,\ j\ \text{odd}
\end{cases}
\qquad
R_n^m(\rho)=\sum_{s=0}^{(n-m)/2}\frac{(-1)^s (n-s)!}{s!\left(\frac{n+m}{2}-s\right)!\left(\frac{n-m}{2}-s\right)!}\rho^{n-2s}.
$$

The Noll normalisation makes them **orthonormal**: $\frac1\pi\int_{\text{disk}} Z_iZ_j\,dA=\delta_{ij}$. So a phase $\varphi=\sum_j a_jZ_j$ has coefficients $a_j=\langle\varphi Z_j\rangle_{\text{pupil}}$ (a plain average) and total variance $\sum_j a_j^2$. With coefficients in radians, $a_j$ is the RMS phase error carried by that mode.

## Turbulence in Zernikes (Noll 1976)
For Kolmogorov turbulence the coefficient variances are known. Tip and tilt carry most of the power:

$$
\langle a_2^2\rangle=\langle a_3^2\rangle \approx 0.449\left(\tfrac{D}{r_0}\right)^{5/3},\quad
\langle a_4^2\rangle\approx 0.0232\left(\tfrac{D}{r_0}\right)^{5/3}.
$$

After removing the first $J$ modes the **residual variance** is $\Delta_J$: $\Delta_1=1.0299$, $\Delta_3=0.134$ (tip/tilt removed), $\Delta_{21}=0.0208$ (all in units of $(D/r_0)^{5/3}$ rad$^2$), and for large $J$, $\Delta_J\approx0.2944\,J^{-\sqrt3/2}$. This is the fitting error of a corrector that only handles $J$ modes, and it matters for the DM later.

![Noll variances](../figures/02_noll_variances.png)

## Code map
- `noll_to_nm(j)` index to $(n,m)$.
- `zernike(j, rho, theta)` one mode; `zernike_basis(j_max, n_pix)` a stack on a pixel grid + the circular mask.
- `project(phase, basis, mask)` and `synthesize(coeffs, basis)` go back and forth.
- `noll_covariance`, `noll_variance`, `noll_residual` the theory.

## What the tests check
Orthonormality (Gram matrix = identity within 1%), closed forms of the first modes, Noll's published $\Delta_J$ table, and that projecting 400 simulated Kolmogorov screens reproduces the variance by order (within 20%).

## Decisions worth knowing
- The constant in Noll's covariance formula is calibrated against a direct numerical integral of the PSD (`NOLL_K = 2.2464`). The tilt value comes out as 0.449 vs. the table's 0.4479. Beyond $J=21$ we use Noll's asymptotic fit because the sum of many small terms drifts.
- The phase-screen constant is `0.0229` (not `0.023`): that is the value that gives exactly $6.88$ in $D(r)$.

## Exercises
1. Plot $Z_{12}$ and $Z_{13}$. Which is sine-type and which is cosine-type? Check against `noll_to_nm`.
2. For $D/r_0=10$, what RMS phase (rad) does tip/tilt carry? How large is the RMS after removing it? (Use `noll_variance` and `noll_residual`.)
3. Why do the coefficient variances come in flat steps in the left plot? (Look at what the modes in one radial order have in common.)
