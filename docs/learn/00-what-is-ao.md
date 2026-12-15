# 00 - What is adaptive optics, and how does a SH-WFS work?

## The problem
Light from a star is a flat wave when it enters the atmosphere. Turbulent air has small temperature differences, so its refractive index varies from place to place. Different parts of the wave travel through slightly different air and arrive early or late. The wave is no longer flat. Its shape (the *wavefront*) is crumpled.

Why you care:

- **Telescopes:** a 1 m telescope should resolve $\lambda/D \approx 0.1''$ at 500 nm, but turbulence limits it to about $1''$ (the *seeing*). Stars twinkle and blur.
- **Laser communication (e.g. satellite to ground):** the beam wanders and breaks up, so the received power fades.
- **Defence optics:** imaging and pointing through the air over long paths has the same blur.

**Adaptive optics (AO)** measures the crumpled wavefront and bends a deformable mirror (DM) the opposite way, many hundreds of times per second.

## The loop
1. Light hits the telescope pupil.
2. A **wavefront sensor** measures the distortion.
3. A **reconstructor** turns measurements into a wavefront (or directly into DM commands).
4. The **DM** applies the conjugate (negative) shape, in units of actuator stroke.
5. Repeat. The sensor now sees only the *residual*, which is why it is a closed loop.

![SH-WFS concept](../figures/00_shwfs_concept.png)

## The Shack-Hartmann sensor
A grid of tiny lenses (the microlens array, MLA) sits in the pupil. Each lens sees one small patch of the wavefront and focuses it to a spot on a detector. A flat wavefront gives a spot straight behind the lens, at its *reference position*. A tilted patch moves the spot.

If a lenslet has focal length $f$ and the local wavefront $W(x,y)$ [m] is tilted, the spot shifts by

$$
\Delta x = f\,\frac{\partial W}{\partial x}, \qquad \Delta y = f\,\frac{\partial W}{\partial y}.
$$

So each subaperture measures the **average slope** of the wavefront over its patch. A 16x16 array gives about 200 usable pairs of slopes (corner lenslets lie outside the round pupil).

Reconstruction means solving: given the slopes $s$, find $W$. Because the slope relation is linear, $s = A\,a$ for coefficients $a$ (Zernike modes or phase values), and we solve it with least squares in a later lesson.

## Where this repo goes
| Step | Question |
|------|----------|
| M1 | How do we simulate turbulence? |
| M2 | How do we describe a wavefront compactly (Zernikes)? |
| M3-M4 | How do we simulate the sensor and find spot centres? |
| M5 | How do we reconstruct the wavefront? |
| M6 | How strong is the turbulence, how fast is it, which way is the wind? |
| M7 | How do we correct it in a closed loop? |
| M8 | Can a neural network help? |

## Code map
`shwfs_lab/config.py` holds `SystemConfig`: telescope size $D$, number of lenslets, wavelength, $r_0$, wind, frame rate and noise. Everything else takes one of these.

## Exercises
1. For $\lambda = 500$ nm and $D = 1$ m, compute $\lambda/D$ in arcseconds. Compare with $1''$ seeing.
2. A lenslet has $f = 5$ mm and the wavefront tilt over it is $1\,\mu$rad. How far does the spot move?
3. Why does the sensor in a closed loop only need a *small* dynamic range, while an open-loop sensor does not?
