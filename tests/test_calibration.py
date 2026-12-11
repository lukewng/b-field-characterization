import numpy as np
import pytest

from qaxismap.calibration import SensorCalibration, bootstrap_ellipsoid, fit_ellipsoid, fit_temperature_coefficient


def _tumble(rng, b, S, hard, n=500, noise=0.05):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ideal = v * np.linalg.norm(b)
    return ideal @ S.T + hard + rng.normal(0, noise, ideal.shape)


def test_ellipsoid_recovers_hard_and_soft_iron():
    rng = np.random.default_rng(0)
    S = np.array([[1.05, 0.02, -0.01], [0.02, 0.97, 0.015], [-0.01, 0.015, 1.02]])
    hard = np.array([-15.0, 8.0, 30.0])
    b = np.array([20.0, 5.0, -40.0])
    m = _tumble(rng, b, S, hard)
    h, W, rms = fit_ellipsoid(m, np.linalg.norm(b))
    np.testing.assert_allclose(h, hard, atol=0.05)
    np.testing.assert_allclose(W @ S, np.eye(3), atol=2e-3)
    assert rms < 0.1
    cross, gains = bootstrap_ellipsoid(m, np.linalg.norm(b), n_boot=50)
    assert all(0 < c < 2 for c in cross) and all(0 < g < 2e-3 for g in gains)


def test_ellipsoid_rejects_degenerate_coverage():
    rng = np.random.default_rng(1)
    m = np.column_stack([rng.normal(size=50), rng.normal(size=50), np.zeros(50)])
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        fit_ellipsoid(m)


def test_temperature_coefficient_with_drift():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 3600, 300)
    T = 24 + 3 * np.sin(t / 900)
    kappa = np.array([0.3, -0.25, 0.6])
    m = 100 + np.outer(t / 3600, [0.5, -0.2, 0.1]) + np.outer(T - 24, kappa) + rng.normal(0, 0.02, (300, 3))
    k, err = fit_temperature_coefficient(t, T, m)
    np.testing.assert_allclose(k, kappa, atol=5 * err.max())


def test_calibration_roundtrip(tmp_path):
    cal = SensorCalibration(hard_iron_ut=np.array([1.0, 2, 3]), kappa_ut_per_k=np.array([0.1, 0.2, 0.3]),
                            cross_axis_sigma_mrad=(0.1, 0.2, 0.3))
    cal.to_json(tmp_path / "c.json")
    back = SensorCalibration.from_json(tmp_path / "c.json")
    np.testing.assert_allclose(back.apply([[2.0, 3, 4]], 26.0), cal.apply([[2.0, 3, 4]], 26.0))
    assert back.cross_axis_sigma_mrad == (0.1, 0.2, 0.3)
