# What to work on next

This is the work queue for the next person or agent. The items come from an outside review of the
repository (2026-12-17) and from the limitations already in the README. **None of them is done.**
Work from the top: the order is by how much each one changes how far the results can be trusted.

Rules that apply to every item: core physics stays in numpy/scipy, every physics claim gets a test
against theory, and if a test disagrees with theory, fix the code instead of loosening the test.
See [AGENTS.md](../AGENTS.md).

## G1. Real data (biggest gap)
Every number in the README comes from this repo's simulator, so the simulator is grading itself.
Even 30 seconds of real data would change that.
- Option A: public adaptive-optics telemetry from an observatory. Write an adapter to the format
  in [data-format.md](data-format.md).
- Option B: build the bench sensor: low-power laser, microlens array, webcam with the lens
  removed, hot-air gun or candle for turbulence.
- Code: `shwfs_lab/io.py` (`load`, `reduce`). It has only ever read files the simulator wrote.
- Done when: a README section shows r0, wind and a reconstructed wavefront from a recording that
  this code did not generate, with the recording's source and licence stated.

## G2. Cross-check against an established tool
Run the same setup in HCIPy, OOPAO or AOtools and show the numbers agree: phase-screen structure
function, spot positions for a known tilt, reconstruction error, closed-loop residual.
- These libraries are allowed in `tests/` only.
- Done when: `tests/test_cross_check.py` passes (skipping if the library is absent) and a table of
  the two sets of numbers is in the docs.

## G3. Say how Strehl is computed, and report the long exposure
The README says open-loop Strehl 0.09 next to 374 nm RMS (4.7 rad at 500 nm). A reviewer will
expect nearly zero, or about (r0/D)^2 = 0.014 for a long exposure.
- What the code does (`shwfs_lab/metrics.py`, `strehl_psf`): the **peak of one instantaneous PSF,
  wherever it falls**, divided by the diffraction peak, then averaged over frames. It ignores
  tip/tilt, and in open loop it picks the brightest speckle.
- Measured 2026-12-17 (r0 = 0.12 m, D = 1 m, L0 = 25 m, 10 m/s, 400 frames spread over 2 s):
  mean short-exposure peak 0.100; with padding 8 instead of 4: 0.101; value at the centre pixel
  0.011; peak of the averaged (long-exposure) PSF 0.025; (r0/D)^2 = 0.014.
- So the number is not a padding error. It is a different definition from the textbook one.
- Also state that the 0.09 to 0.75 result uses the **geometric** sensor (exact slopes plus
  0.02 px noise), not spot images.
- Done when: README and lesson 07 define the metric, and both short- and long-exposure values are
  reported, with a test for the long-exposure one.

## G4. Error budget
Split the closed-loop residual into fitting, temporal (servo lag), noise and aliasing error and
compare each with its textbook formula (fitting: mu (d/r0)^(5/3); temporal: (f_G/f_3dB)^(5/3);
noise: the reconstructor's `noise_propagation`; aliasing: run with and without high-order phase).
- Note: lesson 07 already shows the temporal term rising faster than v^(5/3) between 5 and
  20 m/s. Explain or fix that here.
- Done when: a figure and table show the four terms, their sum, and the measured total.

## G5. Make every number reproducible
- README is missing: 16 detector pixels per lenslet (8 phase samples, oversample 2), photons per
  lenslet (default 500), read noise (default 1 e-), r0 and L0 behind each result.
- The reconstruction numbers (0.207 rad and so on) are from `scripts/bench_reconstruct.py`:
  r0 = 0.12 m, L0 = 25 m, 60 screens, exact slopes, no photon model.
- Done when: each row of the README results table states its conditions and its script.

## G6. Less idealised physics
- Several turbulence layers (the `layers=` argument of `frozen_flow_series` exists; the AO and ML
  results do not use it) and boiling (turbulence that changes as it moves).
- Scintillation (Fresnel propagation between layers).
- A measured interaction matrix: poke actuators through the noisy spot-image sensor instead of
  `dm.slope_response`, which uses exact gradients.
- Misregistration between DM and lenslets (shift, rotation, magnification).

## G7. Housekeeping (about 20 minutes each)
- No `LICENSE` file, so nobody may legally reuse the code. **The owner must choose the licence.**
- No GitHub description, topics or tagged release.
- No reference list. Cite at least: Noll (1976) J. Opt. Soc. Am. 66, 207; Fried (1965)
  J. Opt. Soc. Am. 55, 1427; Southwell (1980) J. Opt. Soc. Am. 70, 998; Fried (1977)
  J. Opt. Soc. Am. 67, 370; Greenwood (1977) J. Opt. Soc. Am. 67, 390; Lane, Glindemann and Dainty
  (1992) Waves in Random Media 2, 209. **Check each against the publisher before adding it.**

## G8. CNN speed
About 1.3 ms per frame on a CPU, too slow for a 1 kHz loop. Either make it faster (ONNX Runtime,
a smaller network, quantisation) and measure it, or keep real-time out of every claim about it.

## Smaller items
- CI installs neither PyTorch nor Streamlit, so those tests run only locally.
- FITS loading failed from a very deep Windows folder; it works from a short path.
- L0 from short records is unreliable.
- The dashboard's Play button and controls were never exercised in a browser.
