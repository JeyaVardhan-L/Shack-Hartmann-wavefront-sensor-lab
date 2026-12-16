"""One closed-loop run with everything a viewer needs per frame (used by app/dashboard.py).

Phases are in radians at the sensing wavelength, DM commands in stroke units.
"""

from __future__ import annotations

import numpy as np

from shwfs_lab import ao_loop as A
from shwfs_lab import centroid as C
from shwfs_lab import metrics as M
from shwfs_lab import reconstruct as R
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig
from shwfs_lab.turbulence import frozen_flow_series

RECONSTRUCTORS = ("modal", "southwell", "fried")
_KW = {"frac": 0.1}


def run_demo(cfg: SystemConfig, gain: float = 0.5, latency: int = 2, n_frames: int = 60,
             closed: bool = True) -> dict:
    """Closed loop with the full spot-image sensor. Returns per-frame arrays.

    Keys: turbulence, residual (n, N, N) [rad]; commands (n, n_act); rms_nm, strehl,
    rms_nm_open, strehl_open (n,).
    """
    system = A.build_system(cfg)
    geom, dm, _ = system
    phases = frozen_flow_series(geom.n_pix, geom.delta, n_frames, cfg.dt, cfg.r0, cfg.L0,
                                wind_speed=cfg.wind_speed, wind_dir=cfg.wind_dir, seed=cfg.seed)
    loop = A.LoopConfig(gain=gain, latency=latency, sensor="spots")
    commands, state = [], np.zeros(dm.n_act)

    def integrator(measured, applied):
        nonlocal state
        commands.append(applied.copy())  # the DM shape during this exposure
        state = np.clip(loop.leak * state - gain * measured, -1.0, 1.0)
        return state.copy()

    res = A.run_loop(cfg, loop, phases, closed, snapshot_frames=tuple(range(n_frames)),
                     system=system, controller=integrator)
    return {
        "turbulence": np.array([res.snapshots[k][0] for k in range(n_frames)]),
        "residual": np.array([res.snapshots[k][1] for k in range(n_frames)]),
        "commands": np.array(commands) if closed else np.zeros((n_frames, dm.n_act)),
        "rms_nm": res.rms_nm, "strehl": res.strehl,
        "rms_nm_open": res.rms_nm_open, "strehl_open": res.strehl_open,
    }


def frame_view(cfg: SystemConfig, phase: np.ndarray, method: str = "modal",
               seed: int = 0) -> dict:
    """What the sensor sees for `phase`: detector image, reconstructed wavefront and PSF.

    `modal` returns the phase on the pupil grid; the zonal methods return one value per
    lenslet, shape (n_sub, n_sub). NaN marks points outside the pupil.
    """
    if method not in RECONSTRUCTORS:
        raise ValueError(f"method must be one of {RECONSTRUCTORS}")
    geom = A.build_system(cfg)[0]
    images = wfs.measure(phase, geom, np.random.default_rng(seed))
    ref = C.reference_centroids(geom, "thresholded_cog", **_KW)
    gain = C.optical_gain(geom, "thresholded_cog", **_KW)
    sx, sy = C.shifts(images, ref, "thresholded_cog", **_KW)
    s = R.slope_vector(*R.shifts_to_gradient(sx, sy, geom, gain), geom)
    if method == "modal":
        recon = R.modal_reconstructor(R.interaction_matrix(geom, 35), 0.05)
        wave = np.where(geom.mask, R.coefficients_to_phase(recon @ s, geom), np.nan)
    else:
        wave = np.full(geom.valid.shape, np.nan)
        wave[geom.valid] = R.zonal_reconstructor(geom, method) @ s
    return {"detector": wfs.detector_frame(images), "wavefront": wave,
            "psf": M.psf(phase * geom.mask, geom.mask)}


def command_map(cfg: SystemConfig, commands: np.ndarray) -> np.ndarray:
    """Actuator commands on the square actuator grid; NaN where there is no actuator."""
    dm = A.build_system(cfg)[1]
    ij = np.rint(dm.xy / dm.pitch + (dm.n_act_side - 1) / 2).astype(int)
    grid = np.full((dm.n_act_side, dm.n_act_side), np.nan)
    grid[ij[:, 1], ij[:, 0]] = commands
    return grid
