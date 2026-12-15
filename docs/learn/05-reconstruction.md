# 05 - Wavefront reconstruction

Code: `shwfs_lab/reconstruct.py`. Tests: `tests/test_reconstruct.py`.

## The problem
The sensor gives, for each of $n_v$ valid lenslets, the mean wavefront gradient $(g_x,g_y)$ [rad/m]. Stack them into a vector $s$ of length $2n_v$ (about 416). We want the wavefront. Slopes are a **linear** function of the wavefront, so every reconstructor is a matrix $R$ and the whole reconstruction is one product:

$$
\hat{\varphi} = R\,s .
$$

Piston (a constant) and, in Fried geometry, the waffle pattern, give zero slope: they are invisible, so the solution is "the smallest one".

## Modal: Zernike least squares
Write $\varphi=\sum_j a_jZ_j$. Slopes are linear in the $a_j$:

$$
s = A\,a, \qquad A_{\cdot j} = \text{slopes of mode } Z_j \text{ with unit coefficient (the interaction matrix)} .
$$

`interaction_matrix(geom, n_modes)` builds $A$ by measuring the mean gradient of each Zernike over each lenslet (same function that tests use as the "true" slopes). The least-squares answer is $\hat a=A^{+}s$. The pseudo-inverse is computed by SVD, $A=U\Sigma V^T$:

$$
A^{+}=V\,\mathrm{diag}\!\Big(\frac{f_i}{\sigma_i}\Big)U^T,\qquad
f_i=\begin{cases}\dfrac{\sigma_i^2}{\sigma_i^2+\lambda^2}&\sigma_i>\text{rcond}\cdot\sigma_{\max}\\[2mm] 0&\text{otherwise}\end{cases}
$$

- **Truncated SVD** (`rcond`): drop the weakest singular values. Those directions are modes the sensor barely sees, so noise on them would be amplified.
- **Tikhonov** (`tikhonov`, $\lambda=$ `tikhonov` $\cdot\sigma_{\max}$): smoothly damp them instead.

Mode 1 (piston) is excluded from $A$ since it makes no slopes.

## Zonal: Southwell and Fried
No basis functions, just phase values on a grid. Two classic ways to relate slopes and phase:

- **Southwell:** phase at the lenslet centres. For neighbours, $\varphi_{i+1}-\varphi_i=\tfrac d2(g_i+g_{i+1})$.
- **Fried:** phase at the lenslet corners. A lenslet's slope is the average of the corner differences, $g_x=\frac{(\varphi_{i,j+1}+\varphi_{i+1,j+1})-(\varphi_{i,j}+\varphi_{i+1,j})}{2d}$. A checkerboard "waffle" gives zero slope in this geometry, so it is unseen and left at zero.

Either way we have $A\varphi=Bs$ and solve with the same regularised pseudo-inverse. `zonal_reconstructor` always returns phases at the lenslet centres so the comparison with modal is simple.

## Noise propagation
If the slopes have independent noise $\sigma$ (in rad/m), the reconstruction error is $\sigma\sqrt{\mathrm{tr}(RR^T)/n_{out}}$ (`noise_propagation`). More modes or less regularisation means more noise gain. The tests check this against Monte Carlo.

## What the tests check
1. Interaction matrix: tilt columns are exactly $4/D$ (analytic), defocus is linear in $x$.
2. **Injected Zernikes are recovered:** from exact slopes to $10^{-6}$ rad; end to end through spot images, correlation centroiding and the reconstructor, the coefficient error is below 5%.
3. Zonal (both geometries) recover a smooth low-order wavefront to within 6% of its RMS and turbulence to within 15%.
4. The Fried waffle really is in the null space and is removed.
5. Noise propagation matches a Monte Carlo; truncation and Tikhonov both lower the noise gain.

Benchmarks and plots (residual RMS, noise propagation, speed) follow in the next chunk.

## Exercises
1. Plot the singular values of `interaction_matrix(geom, 60)`. Where do they fall off? Why would the modes beyond that be risky?
2. Reconstruct with `n_modes` = 5, 20, 60 from the same turbulent slopes. When does adding modes stop helping?
3. The matrix $R$ is computed once. What does that mean for the real-time speed of a reconstructor?
