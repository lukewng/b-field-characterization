import numpy as np
import pytest

from coldions.physics import (
    MU0,
    Coil,
    biot_savart_loop,
    coil_pair,
    helmholtz_center_field,
    homogeneity,
    loop_field_cylindrical,
)


def test_on_axis_matches_closed_form():
    a, current = 0.03, 1.7
    z = np.linspace(-0.1, 0.1, 41)
    _, bz = loop_field_cylindrical(a, current, np.zeros_like(z), z)
    expected = MU0 * current * a**2 / (2 * (a**2 + z**2) ** 1.5)
    np.testing.assert_allclose(bz, expected, rtol=1e-12)


@pytest.mark.parametrize("pt", [[0.01, 0.0, 0.02], [0.02, 0.015, -0.01], [0.05, -0.01, 0.0], [1e-7, 0, 0.01]])
def test_off_axis_matches_biot_savart(pt):
    c = Coil(radius=0.04, n_turns=1, current=2.0)
    np.testing.assert_allclose(c.field(np.array([pt])), biot_savart_loop(0.04, 2.0, [pt]), rtol=1e-6, atol=1e-15)


def test_field_is_divergence_and_curl_free():
    sys_ = coil_pair(0.05, 80, 1.0, separation=0.11, length=0.01, thickness=0.008, n_radial=2, n_axial=2)
    p0 = np.array([0.012, -0.007, 0.015])
    h = 1e-6
    J = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        J[:, k] = (sys_.field([p0 + e])[0] - sys_.field([p0 - e])[0]) / (2 * h)
    scale = np.abs(J).max()
    assert abs(np.trace(J)) < 1e-6 * scale
    assert np.abs(J - J.T).max() < 1e-6 * scale  # curl-free in the source-free region


def test_helmholtz_center_and_flatness():
    R, N, current = 0.05, 100, 0.5
    sys_ = coil_pair(R, N, current)
    assert sys_.field([[0, 0, 0]])[0, 2] == pytest.approx(helmholtz_center_field(R, N, current), rel=1e-12)
    z = 0.002
    h = homogeneity(sys_, (0, 0, 0), z)
    # Helmholtz spacing cancels the 2nd derivative; the leading error is (144/125)(z/R)^4.
    assert h["ptp_rel"] == pytest.approx(144 / 125 * (z / R) ** 4, rel=0.02)
    anti = coil_pair(R, N, current, anti=True)
    assert np.linalg.norm(anti.field([[0, 0, 0]])) < 1e-15


def test_coil_axis_and_center_are_respected():
    c1 = Coil(radius=0.03, n_turns=5, current=1.0, center=(0.01, 0.02, 0.0), axis=(1, 0, 0))
    b = c1.field([[0.01 + 0.005, 0.02, 0.0]])[0]
    assert abs(b[1]) < 1e-15 and abs(b[2]) < 1e-15 and b[0] > 0
