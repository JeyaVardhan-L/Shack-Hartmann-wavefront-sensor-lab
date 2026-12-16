import numpy as np
import pytest

from shwfs_lab import dm as D
from shwfs_lab import reconstruct as R
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab import zernike as Z
from shwfs_lab.config import SystemConfig

CFG = SystemConfig()
GEOM = wfs.make_geometry(CFG)
DM = D.make_dm(GEOM)


def test_layout():
    assert DM.n_act_side == 17 and DM.pitch == pytest.approx(CFG.D / 16)
    assert 240 <= DM.n_act <= 260  # actuators inside the pupil plus one ring outside
    assert np.hypot(DM.xy[:, 0], DM.xy[:, 1]).max() <= CFG.D / 2 + DM.pitch + 1e-12


def test_influence_function_values():
    f = D.gaussian_influence(np.array([0.0, 1.0, 2.0]), 0.15)
    assert f[0] == 1.0 and f[1] == pytest.approx(0.15) and f[2] == pytest.approx(0.15**4)
    # on the grid: an actuator's own pixel neighbourhood peaks at ~1, one pitch away at ~coupling
    k = int(np.argmin(np.hypot(DM.xy[:, 0], DM.xy[:, 1])))  # the actuator nearest the centre
    surf = DM.influence[:, :, k]
    iy, ix = np.unravel_index(surf.argmax(), surf.shape)
    assert surf[iy, ix] == pytest.approx(1.0, abs=0.03)
    step = int(round(DM.pitch / GEOM.delta))
    assert surf[iy, ix + step] == pytest.approx(0.15, abs=0.05)


def test_stroke_units_to_phase():
    cmd = np.zeros(DM.n_act)
    k = int(np.argmin(np.hypot(DM.xy[:, 0], DM.xy[:, 1])))
    cmd[k] = 1.0
    phase, nsat = D.dm_phase(DM, cmd)
    assert nsat == 0
    assert phase.max() == pytest.approx(4 * np.pi * 2.0e-6 / 500e-9, rel=0.03)  # about 50 rad
    # half stroke = half the phase (linear)
    assert D.dm_phase(DM, cmd * 0.5)[0].max() == pytest.approx(phase.max() / 2)


def test_saturation_clips_and_counts():
    cmd = np.zeros(DM.n_act)
    cmd[0], cmd[1], cmd[2] = 3.0, -2.0, 0.5
    phase, nsat = D.dm_phase(DM, cmd)
    clipped = np.clip(cmd, -1, 1)
    assert nsat == 2
    assert np.allclose(phase, D.dm_phase(DM, clipped)[0])


def test_flat_command_is_nearly_flat_in_the_centre():
    phase, _ = D.dm_phase(DM, np.full(DM.n_act, 0.1))
    centre = phase[48:80, 48:80]
    assert centre.std() / centre.mean() < 0.08  # a little ripple from the Gaussian overlap


def test_fitting_error_scales_as_d_over_r0_to_five_thirds():
    rng = np.random.default_rng(0)
    var = {}
    for r0 in (0.1, 0.2):
        v = []
        for _ in range(10):
            ph = T.phase_screen(GEOM.n_pix, GEOM.delta, r0, 25.0, rng)
            res = (ph - D.dm_phase(DM, D.fit_to_surface(ph, DM, GEOM))[0])[GEOM.mask]
            v.append((res - res.mean()).var())
        var[r0] = np.mean(v)
    assert var[0.1] / var[0.2] == pytest.approx(2 ** (5 / 3), rel=0.15)
    # coefficient mu in  sigma^2 = mu (d / r0)^(5/3): literature gives 0.2-0.35 for Gaussian DMs
    mu = var[0.1] / (CFG.subap_size / 0.1) ** (5 / 3)
    assert 0.2 < mu < 0.45
    # and not far from the Noll residual after removing as many Zernikes as there are actuators
    assert var[0.1] == pytest.approx(Z.noll_residual(DM.n_act, 10.0), rel=0.5)


def test_command_matrix_recovers_smooth_commands():
    g_dm = D.slope_response(DM, GEOM)
    cmat = D.command_matrix(g_dm, rcond=0.05)
    # a smooth command pattern: fit of a low-order Zernike wavefront (about 3 rad rms)
    a = np.random.default_rng(1).normal(size=9) * 2.0
    phase = R.coefficients_to_phase(a, GEOM)
    u = D.fit_to_surface(phase, DM, GEOM)
    s = g_dm @ u
    u_back = cmat @ s
    # Piston and waffle commands make no slopes, so compare the surfaces they produce (piston
    # removed), not the raw command vectors.
    p0 = D.dm_phase(DM, u)[0][GEOM.mask]
    p1 = D.dm_phase(DM, u_back)[0][GEOM.mask]
    err = np.std((p1 - p1.mean()) - (p0 - p0.mean())) / np.std(p0)
    assert err < 0.1, err


def test_slopes_to_commands_corrects_wavefront():
    """Measured slopes of a wavefront -> command matrix -> DM with sign flipped -> flat."""
    g_dm = D.slope_response(DM, GEOM)
    cmat = D.command_matrix(g_dm, rcond=0.05)
    a = np.random.default_rng(2).normal(size=9) * 1.5
    phase = R.coefficients_to_phase(a, GEOM)
    gx, gy = wfs.mean_gradient(phase, GEOM)
    u = -cmat @ R.slope_vector(gx, gy, GEOM)
    corrected = (phase + D.dm_phase(DM, u)[0])[GEOM.mask]
    before = phase[GEOM.mask]
    assert corrected.std() < 0.1 * before.std()


def test_lenslet_response_matches_surface_average():
    resp = D.lenslet_response(DM, GEOM)
    assert resp.shape == (GEOM.n_valid, DM.n_act)
    phase, _ = D.dm_phase(DM, np.full(DM.n_act, 0.05))
    assert np.allclose(resp @ np.full(DM.n_act, 0.05), R.phase_at_lenslets(phase, GEOM))
