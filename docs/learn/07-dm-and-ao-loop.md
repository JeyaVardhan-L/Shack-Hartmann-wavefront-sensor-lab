# 07 - Deformable mirror and the closed AO loop

Code: `shwfs_lab/dm.py` (this part), `ao_loop.py` and `metrics.py` (part 2, next chunk).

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
