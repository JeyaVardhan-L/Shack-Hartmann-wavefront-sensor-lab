"""Deformable mirror: actuator grid, Gaussian influence functions, command matrix, stroke units.

Units: commands are in STROKE UNITS (1.0 = the actuator's full stroke, so a command u in
[-1, 1] moves the mirror surface by u * stroke metres). A surface displacement z [m] changes the
reflected phase by 4 pi z / lambda [rad] (light travels the extra path twice). So
    phase_per_stroke = 4 pi stroke / wavelength   [rad per stroke unit].
Actuators sit at the corners of the lenslets (Fried geometry): (n_subaps + 1)^2 positions on a
square grid of pitch d = D / n_subaps. Only those within D/2 + pitch of the centre are active
(one ring outside the pupil: without it the edge slopes cannot be matched and the residual after
correction is about 9x larger).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shwfs_lab.reconstruct import regularised_pinv
from shwfs_lab.wfs import WFSGeometry, _to_patches, mean_gradient


@dataclass(frozen=True)
class DeformableMirror:
    """Actuator layout and influence functions sampled on the WFS pupil grid."""

    n_act_side: int
    pitch: float              # actuator pitch [m]
    coupling: float           # influence at one pitch distance (inter-actuator coupling)
    stroke: float             # max surface displacement per actuator [m]
    wavelength: float         # [m]
    xy: np.ndarray            # (n_act, 2) active actuator positions [m]
    influence: np.ndarray     # (n_pix, n_pix, n_act) surface influence per unit command

    @property
    def n_act(self) -> int:
        return self.xy.shape[0]

    @property
    def phase_per_stroke(self) -> float:
        """Reflected phase [rad] for a command of 1.0 (full stroke): 4 pi stroke / wavelength."""
        return 4 * np.pi * self.stroke / self.wavelength


def gaussian_influence(r_over_pitch: np.ndarray, coupling: float) -> np.ndarray:
    """f(r) = coupling^((r/pitch)^2): 1 at the actuator, `coupling` one pitch away."""
    return coupling ** (np.asarray(r_over_pitch) ** 2)


def make_dm(
    geom: WFSGeometry, coupling: float = 0.15, stroke: float = 2.0e-6, margin: float = 1.0
) -> DeformableMirror:
    """DM matched to the lenslet grid: actuators at lenslet corners, Gaussian influence."""
    cfg = geom.cfg
    n_side = cfg.n_subaps + 1
    pitch = cfg.subap_size
    c = (np.arange(n_side) - (n_side - 1) / 2) * pitch
    ax, ay = np.meshgrid(c, c)
    keep = np.hypot(ax, ay) <= cfg.D / 2 + margin * pitch
    xy = np.stack([ax[keep], ay[keep]], axis=1)
    px = (np.arange(geom.n_pix) - (geom.n_pix - 1) / 2) * geom.delta
    # separable Gaussian: f = coupling^((x-xk)^2/p^2) * coupling^((y-yk)^2/p^2)
    fx = coupling ** (((px[:, None] - xy[None, :, 0]) / pitch) ** 2)  # (n_pix[x], n_act)
    fy = coupling ** (((px[:, None] - xy[None, :, 1]) / pitch) ** 2)  # (n_pix[y], n_act)
    influence = fy[:, None, :] * fx[None, :, :]  # (y, x, act)
    return DeformableMirror(n_side, pitch, coupling, stroke, cfg.wavelength, xy, influence)


def dm_phase(dm: DeformableMirror, commands: np.ndarray) -> tuple[np.ndarray, int]:
    """Phase added by the DM on the pupil grid [rad] for commands in stroke units.

    Commands are clipped to [-1, 1] (saturation). Returns (phase, number_of_saturated_actuators).
    """
    clipped = np.clip(commands, -1.0, 1.0)
    phase = (dm.influence @ clipped) * dm.phase_per_stroke
    return phase, int(np.sum(np.abs(commands) > 1.0))


def lenslet_response(dm: DeformableMirror, geom: WFSGeometry) -> np.ndarray:
    """(nv, n_act): mean phase [rad] over each valid lenslet per unit (full-stroke) command."""
    w = _to_patches(geom.mask.astype(float), geom)
    norm = np.maximum(w.sum(axis=(-2, -1)), 1)
    cols = []
    for k in range(dm.n_act):
        surf = dm.influence[:, :, k] * dm.phase_per_stroke
        cols.append((_to_patches(surf * geom.mask, geom).sum(axis=(-2, -1)) / norm)[geom.valid])
    return np.array(cols).T


def slope_response(dm: DeformableMirror, geom: WFSGeometry) -> np.ndarray:
    """DM interaction matrix G (2 nv, n_act): slopes [rad/m] produced by a unit command of each
    actuator. This is what one measures on a real system by poking each actuator."""
    cols = []
    for k in range(dm.n_act):
        gx, gy = mean_gradient(dm.influence[:, :, k] * dm.phase_per_stroke, geom)
        cols.append(np.concatenate([gx[geom.valid], gy[geom.valid]]))
    return np.array(cols).T


def command_matrix(response: np.ndarray, rcond: float = 0.05, tikhonov: float = 0.0) -> np.ndarray:
    """Pseudo-inverse of a response matrix (truncated SVD + optional Tikhonov), so that
    commands = command_matrix @ measurement reproduces that measurement with the DM.
    Poorly sensed patterns (waffle, actuators at the pupil edge) are removed by the cutoff."""
    return regularised_pinv(response, rcond, tikhonov)


def fit_to_surface(phase: np.ndarray, dm: DeformableMirror, geom: WFSGeometry,
                   tikhonov: float = 1e-3) -> np.ndarray:
    """Commands (stroke units) whose DM phase best matches `phase` [rad] over the pupil, in the
    least-squares sense (what a perfect wavefront sensor plus ideal control would apply)."""
    f = dm.influence[geom.mask] * dm.phase_per_stroke  # (n_lit, n_act)
    return regularised_pinv(f, rcond=0.0, tikhonov=tikhonov) @ phase[geom.mask]
