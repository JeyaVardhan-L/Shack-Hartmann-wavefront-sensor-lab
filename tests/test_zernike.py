import numpy as np
import pytest

from shwfs_lab import turbulence as T
from shwfs_lab import zernike as Z

# Noll (1976) Table: residual variance Delta_J / (D/r0)^(5/3) after removing modes 1..J.
NOLL_DELTA = {
    1: 1.0299, 2: 0.582, 3: 0.134, 4: 0.111, 5: 0.0880, 6: 0.0648, 7: 0.0587, 8: 0.0525,
    9: 0.0463, 10: 0.0401, 11: 0.0377, 15: 0.0279, 21: 0.0208,
}


def test_noll_index_table():
    expected = {1: (0, 0), 2: (1, 1), 3: (1, 1), 4: (2, 0), 5: (2, 2), 6: (2, 2), 7: (3, 1),
                8: (3, 1), 9: (3, 3), 10: (3, 3), 11: (4, 0), 12: (4, 2), 15: (4, 4), 22: (6, 0)}
    for j, nm in expected.items():
        assert Z.noll_to_nm(j) == nm


def test_closed_forms():
    rho, theta, _ = Z.pupil_grid(33)
    s = np.sqrt
    assert np.allclose(Z.zernike(1, rho, theta), 1.0)
    assert np.allclose(Z.zernike(2, rho, theta), 2 * rho * np.cos(theta))
    assert np.allclose(Z.zernike(3, rho, theta), 2 * rho * np.sin(theta))
    assert np.allclose(Z.zernike(4, rho, theta), s(3) * (2 * rho**2 - 1))
    assert np.allclose(Z.zernike(5, rho, theta), s(6) * rho**2 * np.sin(2 * theta))
    assert np.allclose(Z.zernike(6, rho, theta), s(6) * rho**2 * np.cos(2 * theta))
    assert np.allclose(Z.zernike(8, rho, theta), s(8) * (3 * rho**3 - 2 * rho) * np.cos(theta))
    assert np.allclose(Z.zernike(11, rho, theta), s(5) * (6 * rho**4 - 6 * rho**2 + 1))


def test_orthonormal_on_unit_disk():
    basis, mask = Z.zernike_basis(36, 256)
    gram = np.tensordot(basis, basis, axes=([1, 2], [1, 2])) / mask.sum()
    assert np.abs(gram - np.eye(36)).max() < 0.01


def test_project_synthesize_roundtrip():
    basis, mask = Z.zernike_basis(15, 128)
    a = np.random.default_rng(0).normal(size=15)
    a2 = Z.project(Z.synthesize(a, basis), basis, mask)
    assert np.allclose(a2, a, atol=0.03)  # a pixelised disk is orthonormal to ~1%


@pytest.mark.parametrize("j_max", sorted(NOLL_DELTA))
def test_noll_residual_table(j_max):
    # Delta_J is a small difference of big numbers, so allow 0.003 absolute (0.3% of Delta_1).
    assert Z.noll_residual(j_max) == pytest.approx(NOLL_DELTA[j_max], abs=0.003)


def test_noll_variance_known_values():
    var = Z.noll_variance(11)
    assert var[1] == pytest.approx(0.449, abs=0.003) and var[2] == pytest.approx(var[1])
    assert var[3] == pytest.approx(0.0232, abs=0.0005)  # defocus


def test_covariance_symmetric_and_tilt_zero_correlation():
    cov = Z.noll_covariance(21)
    assert np.allclose(cov, cov.T)
    assert cov[1, 2] == 0  # x-tilt and y-tilt are uncorrelated
    assert cov[3, 10] != 0  # defocus and spherical (both m=0) are correlated
    assert cov[3, 10] == pytest.approx(-0.0039, abs=0.0003)  # Noll: C(4, 11) < 0


def test_simulated_turbulence_reproduces_noll_variance():
    n_pix, d_over_r0 = 32, 12.8
    delta, r0 = 0.08, 0.2  # 5.12 m screen; pupil D = 32 px = 2.56 m
    basis, mask = Z.zernike_basis(10, n_pix)
    rng = np.random.default_rng(11)
    a = []
    for _ in range(400):
        s = T.phase_screen(64, delta, r0, np.inf, rng)
        a.append(Z.project(s[16:48, 16:48], basis, mask))
    meas = (np.array(a) ** 2).mean(axis=0)
    theory = Z.noll_variance(10, d_over_r0)
    orders = {"tilt": [1, 2], "focus+astig": [3, 4, 5], "coma+trefoil": [6, 7, 8, 9]}
    for name, idx in orders.items():
        assert meas[idx].mean() == pytest.approx(theory[idx].mean(), rel=0.2), name


def test_noll_residual_asymptote_is_continuous():
    assert Z.noll_residual(22) == pytest.approx(Z.noll_residual(21), rel=0.12)
