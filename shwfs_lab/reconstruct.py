"""Wavefront reconstruction from SH-WFS slopes: zonal (Southwell, Fried) and modal (Zernike).

Slope vector convention: s = [gx_1..gx_nv, gy_1..gy_nv], the mean wavefront gradient
[rad/m] of the nv valid lenslets (row-major order of `geom.valid`). Phases are in rad.
Every reconstructor here is a matrix R, so  phase = R @ s  (one matrix-vector product).
"""

from __future__ import annotations

import numpy as np

from shwfs_lab.wfs import WFSGeometry, _to_patches, mean_gradient
from shwfs_lab.zernike import noll_to_nm, pupil_grid, zernike  # noqa: F401  (noll_to_nm re-export)


def slope_vector(gx: np.ndarray, gy: np.ndarray, geom: WFSGeometry) -> np.ndarray:
    """Stack the valid-lenslet gradients (n_sub, n_sub) into s = [gx; gy]."""
    return np.concatenate([gx[geom.valid], gy[geom.valid]])


def shifts_to_gradient(sx, sy, geom: WFSGeometry, gain: float = 1.0):
    """Centroid shifts [px] -> gradient [rad/m]:  g = shift / (gain * gradient_to_shift)."""
    k = 1.0 / (gain * geom.gradient_to_shift)
    return sx * k, sy * k


def phase_at_lenslets(phase: np.ndarray, geom: WFSGeometry) -> np.ndarray:
    """Mean phase over the lit pixels of each valid lenslet, shape (nv,)."""
    w = _to_patches(geom.mask.astype(float), geom)
    total = _to_patches(phase * geom.mask, geom).sum(axis=(-2, -1))
    return (total / np.maximum(w.sum(axis=(-2, -1)), 1))[geom.valid]


def residual_rms(est: np.ndarray, true: np.ndarray) -> float:
    """RMS of (est - true) after removing the mean (piston), same units as the inputs."""
    d = est - true
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def regularised_pinv(a: np.ndarray, rcond: float = 1e-3, tikhonov: float = 0.0) -> np.ndarray:
    """Pseudo-inverse of `a` through its SVD  A = U S V^T.

    Singular values s_i <= rcond * s_max are dropped (truncated SVD). The rest are filtered with
    f_i = s_i^2 / (s_i^2 + lam^2), lam = tikhonov * s_max  (Tikhonov; 0 = no filter):
        A^+ = V diag(f_i / s_i) U^T.
    """
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    keep = s > rcond * s[0]
    lam2 = (tikhonov * s[0]) ** 2
    filt = np.zeros_like(s)
    filt[keep] = s[keep] / (s[keep] ** 2 + lam2)
    return (vt.T * filt) @ u.T


# ------------------------------------------------------------------------------- modal


def interaction_matrix(geom: WFSGeometry, n_modes: int) -> np.ndarray:
    """Slopes produced by one radian of each Zernike mode j = 2 .. n_modes+1 (piston skipped).

    Shape (2 nv, n_modes). Column k is the slope vector s of Z_{k+2}: the mean gradient of the
    mode over every lenslet (central differences on the pupil grid, rad/m for 1 rad of mode).
    """
    rho, theta, _ = pupil_grid(geom.n_pix)
    cols = []
    for j in range(2, n_modes + 2):
        gx, gy = mean_gradient(zernike(j, rho, theta), geom)  # unmasked polynomial: smooth edges
        cols.append(slope_vector(gx, gy, geom))
    return np.array(cols).T


def modal_reconstructor(
    interaction: np.ndarray, rcond: float = 1e-3, tikhonov: float = 0.0
) -> np.ndarray:
    """Slopes -> Zernike coefficients [rad] (modes 2..n+1):  a = A^+ s  (A = interaction).

    The columns of A are first scaled to unit length. Without that, singular values would just
    reflect how steep each mode is (high orders have huge gradients) and a cutoff would throw
    away the low-order modes. After scaling, small singular values mean "nearly a combination of
    other modes" (poorly separable, noise-amplifying), which is what we want to cut.
    """
    norm = np.linalg.norm(interaction, axis=0)
    return regularised_pinv(interaction / norm, rcond, tikhonov) / norm[:, None]


def coefficients_to_phase(
    coeffs: np.ndarray, geom: WFSGeometry, masked: bool = False
) -> np.ndarray:
    """Zernike modes 2..n+1 with given coefficients -> phase on the pupil grid [rad].

    By default the polynomial is evaluated on the whole grid (like a turbulence screen, which
    also exists outside the pupil) so edge gradients are well defined; masked=True zeroes it
    outside the pupil, for plotting.
    """
    rho, theta, mask = pupil_grid(geom.n_pix)
    phase = sum(c * zernike(j, rho, theta) for j, c in enumerate(coeffs, start=2))
    return phase * mask if masked else phase


# ------------------------------------------------------------------------------- zonal


def _index_map(valid: np.ndarray) -> np.ndarray:
    idx = -np.ones(valid.shape, dtype=int)
    idx[valid] = np.arange(valid.sum())
    return idx


def southwell_matrices(geom: WFSGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Southwell geometry (phase at lenslet centres): returns (A, B) with A phi = B s.

    For horizontal neighbours i, i+1:  phi_{i+1} - phi_i = (d/2)(gx_i + gx_{i+1})
    and the same vertically with gy.  Only pairs where both lenslets are valid are used.
    """
    valid, d = geom.valid, geom.cfg.subap_size
    idx, nv = _index_map(valid), int(valid.sum())
    n = valid.shape[0]
    rows_a, rows_b = [], []
    for i in range(n):
        for j in range(n):
            if not valid[i, j]:
                continue
            for di, dj, off in ((0, 1, 0), (1, 0, nv)):  # right neighbour (gx), lower (gy)
                i2, j2 = i + di, j + dj
                if i2 < n and j2 < n and valid[i2, j2]:
                    a = np.zeros(nv)
                    a[idx[i2, j2]], a[idx[i, j]] = 1.0, -1.0
                    b = np.zeros(2 * nv)
                    b[off + idx[i, j]] = b[off + idx[i2, j2]] = d / 2
                    rows_a.append(a)
                    rows_b.append(b)
    return np.array(rows_a), np.array(rows_b)


def fried_matrix(geom: WFSGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Fried geometry (phase at lenslet corners): returns (G, M) with s = G phi_corners.

    gx = [(p(i,j+1)+p(i+1,j+1)) - (p(i,j)+p(i+1,j))] / 2d, gy likewise. G is (2nv, n_corners).
    M (nv, n_corners) averages the 4 corners of each lenslet to its centre.
    """
    valid, d = geom.valid, geom.cfg.subap_size
    n = valid.shape[0]
    used = np.zeros((n + 1, n + 1), bool)
    for di in (0, 1):
        for dj in (0, 1):
            used[di : n + di, dj : n + dj] |= valid
    corner = _index_map(used)
    nv, nc = int(valid.sum()), int(used.sum())
    g, m = np.zeros((2 * nv, nc)), np.zeros((nv, nc))
    for k, (i, j) in enumerate(np.argwhere(valid)):
        c = {(a, b): corner[i + a, j + b] for a in (0, 1) for b in (0, 1)}
        g[k, [c[0, 1], c[1, 1]]] = 1 / (2 * d)
        g[k, [c[0, 0], c[1, 0]]] = -1 / (2 * d)
        g[nv + k, [c[1, 0], c[1, 1]]] = 1 / (2 * d)
        g[nv + k, [c[0, 0], c[0, 1]]] = -1 / (2 * d)
        m[k, list(c.values())] = 0.25
    return g, m


def zonal_reconstructor(
    geom: WFSGeometry, geometry: str = "southwell", rcond: float = 1e-3, tikhonov: float = 0.0
) -> np.ndarray:
    """Slopes -> phase at the valid lenslet centres [rad], shape (nv, 2 nv). Piston is zero-mean.

    geometry 'southwell': R = A^+ B.   geometry 'fried': R = M G^+ (corner phases averaged to
    centres). The Fried waffle pattern is invisible to slopes; the pseudo-inverse sets it to 0.
    """
    if geometry == "southwell":
        a, b = southwell_matrices(geom)
        return regularised_pinv(a, rcond, tikhonov) @ b
    if geometry == "fried":
        g, m = fried_matrix(geom)
        return m @ regularised_pinv(g, rcond, tikhonov)
    raise ValueError("geometry must be 'southwell' or 'fried'")


def noise_propagation(recon: np.ndarray) -> float:
    """RMS output error per unit white slope noise: sqrt(trace(R R^T) / n_out).

    If every slope has independent noise of std sigma [rad/m], the reconstructed phase (or
    coefficient) has RMS noise  sigma * noise_propagation(R)  [rad per rad/m -> metres].
    """
    return float(np.sqrt(np.trace(recon @ recon.T) / recon.shape[0]))
