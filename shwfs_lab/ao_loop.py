"""Closed-loop AO simulation: turbulence -> WFS -> command matrix -> leaky integrator -> DM.

One frame k:
  1. residual phase  r_k = turbulence_k + DM_phase(commands applied now)          [rad]
  2. WFS measures slopes of r_k (geometric model with noise, or full spot images + centroids)
  3. integrator state  u <- leak * u - gain * C s_k                                (stroke units)
  4. the DM applies that state `latency` frames later (latency = 1: before the next frame;
     2 adds one more frame of delay, typical for read-out + computation).
For a static aberration and leak = 1 the controllable error obeys
    e_{k+1} = e_k - gain * e_{k+1-latency},
geometric convergence (1 - gain)^k for latency 1, stable only for gain < 1 for latency 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from shwfs_lab import centroid as C
from shwfs_lab import dm as D
from shwfs_lab import metrics as M
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig
from shwfs_lab.reconstruct import shifts_to_gradient, slope_vector
from shwfs_lab.turbulence import frozen_flow_series


@dataclass(frozen=True)
class LoopConfig:
    gain: float = 0.5
    leak: float = 0.99            # 1.0 = pure integrator
    latency: int = 2              # frames between measuring and applying (>= 1)
    slope_noise_px: float = 0.02  # geometric sensor: white slope noise [px rms]
    sensor: str = "geometric"     # "geometric" (fast) or "spots" (full spot images + CoG)
    rcond: float = 0.003          # SVD cutoff of the command matrix
    strehl_every: int = 1         # PSF Strehl every n frames (others NaN); FFT dominates run time


@dataclass
class LoopResult:
    rms_nm: np.ndarray            # (n_frames,) residual RMS with the loop on
    strehl: np.ndarray            # PSF-peak Strehl with the loop on
    rms_nm_open: np.ndarray       # same, with no correction (DM flat)
    strehl_open: np.ndarray
    saturated: np.ndarray         # number of saturated actuators per frame
    snapshots: dict = field(default_factory=dict)  # frame -> (turbulence, residual) phases


@lru_cache(maxsize=8)
def build_system(cfg: SystemConfig):
    """(geometry, DM, command matrix) for a config. The poke calibration takes some seconds."""
    geom = wfs.make_geometry(cfg)
    dm = D.make_dm(geom)
    return geom, dm, D.command_matrix(D.slope_response(dm, geom))


def _make_sensor(cfg, geom, loop: LoopConfig, rng):
    """Returns measure(residual_phase) -> slope vector [rad/m]."""
    if loop.sensor == "geometric":
        sigma = loop.slope_noise_px / geom.gradient_to_shift

        def measure(phase):
            gx, gy = wfs.mean_gradient(phase, geom)
            s = slope_vector(gx, gy, geom)
            return s + rng.normal(0.0, sigma, s.shape)

        return measure
    if loop.sensor == "spots":
        kw = {"frac": 0.1}
        ref = C.reference_centroids(geom, "thresholded_cog", **kw)
        gain = C.optical_gain(geom, "thresholded_cog", **kw)

        def measure(phase):
            sx, sy = C.shifts(wfs.measure(phase, geom, rng), ref, "thresholded_cog", **kw)
            gx, gy = shifts_to_gradient(sx, sy, geom, gain)
            return slope_vector(gx, gy, geom)

        return measure
    raise ValueError("sensor must be 'geometric' or 'spots'")


def run_loop(
    cfg: SystemConfig, loop: LoopConfig, phases: np.ndarray, closed: bool = True,
    snapshot_frames: tuple = (), system=None, seed: int = 0, controller=None,
) -> LoopResult:
    """Run the loop over a stack of turbulence phases (n_frames, n_pix, n_pix) [rad].

    `closed=False` leaves the DM flat (open loop). The open-loop RMS/Strehl of the same
    turbulence are always recorded for comparison.

    `controller(measured, applied) -> command` replaces the leaky integrator: `measured` is
    C s (the residual in command space), `applied` the command on the DM during that exposure.
    """
    geom, dm, cmat = system or build_system(cfg)
    rng = np.random.default_rng(seed)
    measure = _make_sensor(cfg, geom, loop, rng)
    n = len(phases)
    out = LoopResult(*(np.zeros(n) for _ in range(5)))
    state = np.zeros(dm.n_act)
    history = [np.zeros(dm.n_act)]  # history[j] = integrator state after frame j-1
    for k in range(n):
        turb = phases[k]
        applied = history[max(len(history) - loop.latency, 0)] if closed else np.zeros(dm.n_act)
        dm_ph, _ = D.dm_phase(dm, applied)
        resid = turb + dm_ph
        out.rms_nm_open[k] = M.residual_rms_nm(turb, geom.mask, cfg.wavelength)
        do_s = k % loop.strehl_every == 0
        out.strehl_open[k] = M.strehl_psf(turb * geom.mask, geom.mask) if do_s else np.nan
        out.rms_nm[k] = M.residual_rms_nm(resid, geom.mask, cfg.wavelength)
        out.strehl[k] = M.strehl_psf(resid * geom.mask, geom.mask) if do_s else np.nan
        if k in snapshot_frames:
            out.snapshots[k] = (turb * geom.mask, resid * geom.mask)
        if closed:
            measured = cmat @ measure(resid)
            if controller is None:
                state = loop.leak * state - loop.gain * measured
            else:
                state = controller(measured, applied)
            out.saturated[k] = np.sum(np.abs(state) > 1.0)  # actuators asking for > full stroke
            state = np.clip(state, -1.0, 1.0)  # anti-windup: the state cannot exceed the stroke
            history.append(state.copy())
    return out


def simulate(cfg: SystemConfig, loop: LoopConfig, n_frames: int = 400, closed: bool = True,
             snapshot_frames: tuple = (), seed: int | None = None) -> LoopResult:
    """Frozen-flow turbulence from `cfg` (r0, L0, wind, frame rate) through `run_loop`."""
    geom = build_system(cfg)[0]
    seed = cfg.seed if seed is None else seed
    phases = frozen_flow_series(geom.n_pix, geom.delta, n_frames, cfg.dt, cfg.r0, cfg.L0,
                                wind_speed=cfg.wind_speed, wind_dir=cfg.wind_dir, seed=seed)
    return run_loop(cfg, loop, phases, closed, snapshot_frames, seed=seed + 1)
