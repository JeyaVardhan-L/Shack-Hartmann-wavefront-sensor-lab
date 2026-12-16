# PLAN

Build pace: real time, one chunk at a time. Minimum gap between chunk start times is 21 minutes.
Times are local (IST), all on 2026-12-16. Tick a chunk when its last commit lands.

| # | Start | Milestone | What gets built | Files touched | What you should study | Commits | Done |
|---|-------|-----------|-----------------|---------------|-----------------------|---------|------|
| 1 | 00:05 | M0 | Repo skeleton, venv, pins, ruff, pytest, CI, `SystemConfig`, concept figure, README, this plan, lesson 00 | `pyproject.toml`, `requirements.txt`, `.github/`, `shwfs_lab/config.py`, `scripts/make_fig_m0.py`, `docs/learn/00-*` | What AO is; how a SH-WFS turns tilt into spot shift | 1-2 | [x] |
| 2 | 00:47 | M1a | FFT phase screens (Kolmogorov, von Karman) with subharmonics; structure-function and variance tests | `turbulence.py`, `tests/test_turbulence.py` | Kolmogorov PSD, why FFT screens lack low frequencies, subharmonics | 2 | [x] |
| 3 | 01:22 | M1b | Frozen-flow time series (sub-pixel shift), lesson 01, figure | `turbulence.py`, `scripts/make_fig_m1.py`, `docs/learn/01-*` | Taylor frozen flow, Fourier shift theorem | 1-2 | [x] |
| 4 | 02:07 | M2 | Noll Zernikes, Noll covariance/variance, orthonormality + variance tests, lesson 02 | `zernike.py`, tests, `docs/learn/02-*` | Noll indexing, radial polynomials, residual variance table | 2 | [x] |
| 5 | 02:55 | M3 | SH-WFS forward model: pupil, lenslets, FFT spots, photon/read noise; tip/tilt test; lesson 03 | `wfs.py`, tests, `docs/learn/03-*` | Spot formation by FFT, sampling, slope-shift relation | 2 | [x] |
| 6 | 03:37 | M4 | CoG, thresholded CoG, weighted CoG, correlation centroiding; benchmark vs photons and runtime; lesson 04 | `centroid.py`, `scripts/run_benchmarks.py`, tests | Centroid bias and noise, thresholding | 2 | [x] |
| 7 | 04:27 | M5a | Zonal (Southwell) + modal reconstructors, interaction matrix, SVD / Tikhonov; recovery tests | `reconstruct.py`, tests | Slope model, least squares, SVD truncation | 2 | [x] |
| 8 | 05:03 | M5b | Reconstructor benchmark (RMS, noise propagation, speed), figures, lesson 05 | `scripts/run_benchmarks.py`, `docs/learn/05-*` | Noise propagation, trade-offs | 1-2 | [x] |
| 9 | 05:47 | M6a | r0 from Zernike variance and from slope variance (DIMM-style), seeing, L0 | `characterize.py`, tests | Slope variance theory, DIMM | 2 | [x] |
| 10 | 06:34 | M6b | tau0, Greenwood frequency, wind from slope cross-correlation; accuracy table; lesson 06 | `characterize.py`, tests, `docs/learn/06-*` | Temporal structure function, wind estimation | 2 | [x] |
| 11 | 07:12 | M7a | DM: actuators, Gaussian influence, command matrix, stroke units, saturation; lesson 07 part 1 | `dm.py`, tests | Influence functions, fitting error | 1-2 | [x] |
| 12 | 08:14 | M7b | Closed loop with leaky integrator + latency, Strehl metrics, open vs closed plots, GIF | `ao_loop.py`, `metrics.py`, `scripts/run_ao_loop.py`, `docs/learn/07-*` | Loop gain, rejection, servo lag | 2-3 | [x] |
| 13 | 09:22 | M8a | Dataset builder, CNN slopes -> Zernike, comparison with modal at low SNR | `ml/`, `scripts/generate_dataset.py`, lesson 08 part 1 | Supervised learning on slopes, honest comparison | 2 | [x] |
| 14 | 10:22 | M8b | Temporal predictor, latency compensation in the loop, honest results | `ml/`, lesson 08 part 2 | Prediction vs servo lag | 2 | [x] |
| 15 | 11:32 | M9 | Streamlit dashboard, `io.py` loaders, final README, results table, limitations, DIY hardware future work | `app/`, `io.py`, `README.md` | Plugging in real data | 2-3 | [x] |

## Decisions

- Python: only 3.14 is installed here, so the venv and pins use 3.14. Code uses nothing newer than 3.11 features, and `pyproject.toml` says `>=3.11`. CI runs 3.14 so it matches the pins.
- Slope convention: slopes are wavefront gradients in rad/m of aperture (or equivalently spot shift in pixels). Fixed in M3 and documented there.
- `io.py` is built in chunk 15 but the loader's metadata schema is drafted in chunk 5 notes; a data-format doc ships with the loader.
- PyTorch and Streamlit go in separate optional requirement files (`requirements-ml.txt`, `requirements-app.txt`) so CI stays fast.
- Cross-checks against HCIPy/aotools are optional tests that skip when the package is missing.
- Phase screens: plain FFT + 3x3 centre-sampled subharmonics (Schmidt) under-estimated D(r) by 10-30% at 1 m lags. Fix: the 7x7 cells nearest f=0 are handled outside the FFT by sinusoids with random frequency inside each cell (variance = PSD integral over the cell), recursed 10 levels. Result: D(r) within ~3% for 2 px to 1.3 m lags (tests allow 10%). Cause was missing sub-1e-3 c/m power: Kolmogorov D(r) share from below f_min goes as f_min^(1/3), which decays slowly.
- Zernikes: phase PSD constant changed to 0.0229 (gives D = 6.88 exactly). Noll covariance constant calibrated to the numerical tilt integral; asymptotic fit used for Delta_J beyond J = 21.
- WFS: lenslet spot via FFT of its own patch (npx = pix_per_subap/oversample phase samples, zero-padded to the window). Slopes are mean wavefront gradients in rad/m; `geom.gradient_to_shift` converts to pixels. Lenslets with <50% illumination are dropped. Tilt tests use a fine direct DFT peak search because plain CoG is biased ~13% low by the window cut (handled in M4).
- Centroiding: shifts are measured against a per-lenslet reference computed with the same method. `optical_gain` (px per true px) is measured separately; plain CoG and thresholded CoG have gains of 0.94 and 1.12 and are slightly sign-asymmetric because the window has an even size. Correlation uses a template plus a direct-DFT sub-pixel refinement.
- Reconstruction: every reconstructor is a precomputed matrix (SVD pseudo-inverse with rcond truncation and optional Tikhonov). Zernike coefficients exclude piston (modes 2..n+1). Zonal results are always returned at lenslet centres (Fried corners are averaged). Test phases are evaluated unmasked on the whole grid so that edge-lenslet gradients are well defined.
- Modal reconstructor scales interaction-matrix columns to unit length before the SVD (otherwise rcond kills low-order modes). Defaults: no cutoff up to ~90 modes, rcond 0.1 for ~200 modes.
- Characterisation: r0 is estimated three ways (Zernike variance, DIMM closed form, exact lenslet-sinc slope-variance model fit). L0 comes from the tilt variance because slope variance barely constrains it. Zernike r0 is biased high by ~5% by modal truncation; documented, tolerance 12%.
- Temporal estimators live in `temporal.py` (characterize.py would exceed 300 lines). Wind comes from the slope cross-correlation peak track; a temporal-structure-function fit is the cross-check. tau0 = 0.314 r0/v. L0 is only trustworthy from long records (documented). Frozen-flow window margin for the spline prefilter raised to 12 px.
- DM: actuators at lenslet corners plus one ring outside the pupil (margin = 1 pitch; margin 0.5 left a 9x larger residual). Commands are in stroke units, phase_per_stroke = 4 pi stroke / lambda, stroke 2 um, Gaussian coupling 0.15. Slope-to-command via poke matrix and regularised pseudo-inverse.
- Branching (user request, 2026-12-16): chunks 13-14 (ML) are developed on branch `ml-upgrade` and chunk 15 (dashboard, io.py, final README) on branch `dashboard`, each created from `main`, pushed, and merged into `main` with a normal merge commit when done. No force-push, no history rewriting.
- Chunk 12 actually started at 08:36 (the 08:14 slot was missed when the session clock jumped); chunks 13-15 keep their times (all gaps stay >= 21 min). Loop: latency L means a command takes effect L frames after the measurement; Strehl uses the PSF peak. Open-loop reference is recorded in every run.
- ML (chunk 13): targets are the first 20 Zernike modes (j=2..21); baselines are the classical pseudo-inverse and a per-photon-bin ridge regression (the strongest linear competitor). PyTorch stays optional; its test uses importorskip so CI runs without it.
- Chunk 14: predictive control learns the change of the pseudo-open-loop command; baselines include a per-wind linear filter so the CNN is not compared only with weak ones. The run finished about 13:00 (restarts and a clock jump), past chunk 15's 11:32 slot, so chunk 15 starts right after the merge (more than 21 min after chunk 14 started).
- Chunk 15 started 13:07 (after the chunk 14 overrun). The dashboard's control loop uses the DM command matrix; its reconstructor selector changes only the display panel. FITS was verified in a short-path environment because Windows cannot load astropy's FITS module from this deep folder.
