# Shack-Hartmann wavefront sensor lab

A small, readable Python lab for **wavefront reconstruction and turbulence characterisation with a Shack-Hartmann wavefront sensor (SH-WFS)**, built from scratch in numpy/scipy. Based on ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 9.

> Atmospheric turbulence distorts a flat wavefront. An SH-WFS samples it with a microlens array, making a spot field. Spot shifts give local slopes. From the slopes we reconstruct the wavefront and its Zernike coefficients. The conjugate is sent as an actuator map to a deformable mirror to correct the distortion in real time.

There is no ISRO dataset here, so the project **simulates** SH-WFS time series with a physics model and has a loader so real data can be dropped in later.

![SH-WFS concept](docs/figures/00_shwfs_concept.png)

![Structure function: simulation vs theory](docs/figures/01_structure_function.png)

## Status
The repo grows chunk by chunk, see [PLAN.md](PLAN.md). Each chunk adds code, tests and a lesson in [docs/learn/](docs/learn/).

| Milestone | Topic | Lesson | Status |
|-----------|-------|--------|--------|
| M0 | Setup, AO and SH-WFS basics | [00](docs/learn/00-what-is-ao.md) | done |
| M1 | Turbulence phase screens, frozen flow | [01](docs/learn/01-turbulence.md) | done |
| M2 | Zernike polynomials, Noll statistics | [02](docs/learn/02-zernike.md) | done |
| M3 | SH-WFS forward model | [03](docs/learn/03-shwfs-model.md) | done |
| M4 | Centroiding (4 methods + benchmark) | [04](docs/learn/04-centroiding.md) | done |
| M5 | Reconstruction (zonal + modal, benchmark) | [05](docs/learn/05-reconstruction.md) | done |
| M6 | Turbulence characterisation (r0, seeing, L0, tau0, wind, Greenwood) | [06](docs/learn/06-characterisation.md) | done |
| M7 | DM and closed-loop AO (Strehl 0.09 -> 0.75 at r0=12 cm, wind 10 m/s) | [07](docs/learn/07-dm-and-ao-loop.md) | done |
| M8 | ML: CNN reconstructor and predictor (Strehl 0.50 -> 0.83 at 20 m/s; loses to a tuned linear filter at 30 m/s) | [08](docs/learn/08-machine-learning.md) | done |
| M9 | Dashboard and polish | - | planned |

## How to run
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -e .
# optional ML extras (PyTorch): pip install -r requirements-ml.txt
python -m pytest -q
ruff check .
```

## Layout
```
shwfs_lab/   the package (small flat modules)
scripts/     figure, dataset and benchmark scripts
tests/       one test file per module, checked against theory
docs/learn/  lessons;  docs/figures/  plots used in them
data/        generated data (git-ignored; regenerate with scripts/)
```

Rules of this repo: physics written from scratch in numpy/scipy, SI units, every physics claim tested against theory.
