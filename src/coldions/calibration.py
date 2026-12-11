"""Magnetometer calibration.

1. **Hard/soft-iron calibration** - tumble the probe in a uniform field (coils off).  The
   ideal readings lie on a sphere; offsets and gain/cross-axis errors map it to an ellipsoid
   ``(m - b)^T A (m - b) = 1``.  An algebraic least-squares quadric fit gives ``b`` and
   ``A``; the correction is ``W = A^{1/2}`` scaled to preserve the mean field magnitude.
2. **Temperature coefficient** - hold the probe still while its temperature changes and
   regress the readings on temperature, with a polynomial in time absorbing slow field drift.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class SensorCalibration:
    hard_iron_ut: np.ndarray = field(default_factory=lambda: np.zeros(3))
    soft_iron_inv: np.ndarray = field(default_factory=lambda: np.eye(3))
    kappa_ut_per_k: np.ndarray = field(default_factory=lambda: np.zeros(3))
    kappa_stderr: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t_ref_c: float = 25.0
    ellipsoid_rms_residual: float | None = None
    # 1-sigma calibration uncertainties from bootstrapping the tumble data:
    cross_axis_sigma_mrad: tuple = (0.0, 0.0, 0.0)   # symmetric xy, xz, yz terms of W
    gain_sigma_rel: tuple = (0.0, 0.0, 0.0)          # diagonal (relative axis gains)

    def apply(self, readings, temp_c=None) -> np.ndarray:
        """Calibrated readings (uT).  ``readings`` has shape (N, 3); ``temp_c`` scalar or (N,)."""
        m = (np.asarray(readings, dtype=float) - self.hard_iron_ut) @ np.asarray(self.soft_iron_inv).T
        if temp_c is not None:
            dt = np.nan_to_num(np.asarray(temp_c, dtype=float) - self.t_ref_c)
            m = m - np.atleast_1d(dt)[:, None] * np.asarray(self.kappa_ut_per_k)
        return m

    def to_json(self, path) -> None:
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def from_json(cls, path) -> SensorCalibration:
        with open(path) as f:
            d = json.load(f)
        d["cross_axis_sigma_mrad"] = tuple(d.get("cross_axis_sigma_mrad", (0.0, 0.0, 0.0)))
        d["gain_sigma_rel"] = tuple(d.get("gain_sigma_rel", (0.0, 0.0, 0.0)))
        for k in ("hard_iron_ut", "soft_iron_inv", "kappa_ut_per_k", "kappa_stderr"):
            d[k] = np.asarray(d[k], dtype=float)
        return cls(**d)


def fit_ellipsoid(readings, field_magnitude_ut: float | None = None):
    """Fit hard-iron offset and soft-iron correction from tumbling data.

    Returns ``(hard_iron, W, rms)`` where calibrated = W (m - hard_iron) lies on a sphere of
    radius ``field_magnitude_ut`` and ``rms`` is the rms deviation of calibrated magnitudes
    from that radius.

    Tumbling fixes offsets, relative gains and cross-axis terms but *not* the absolute scale:
    pass the ambient field magnitude measured with a reference magnetometer (e.g. a
    fluxgate).  Without it the mean raw radius is used and the absolute scale error is
    absorbed into the fitted coil gains.
    """
    m = np.asarray(readings, dtype=float)
    if m.shape[0] < 9:
        raise ValueError("need at least 9 orientations")
    c0 = m.mean(axis=0)
    spread = np.linalg.eigvalsh(np.cov((m - c0).T))
    if spread[0] < 0.05 * spread[-1]:
        raise ValueError("orientation coverage too poor: the readings do not span all three axes")
    s = np.std(m - c0)
    x, y, z = ((m - c0) / s).T  # centre and scale for conditioning
    D = np.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z], axis=1)
    p, *_ = np.linalg.lstsq(D, np.ones_like(x), rcond=None)
    A = np.array([[p[0], p[3], p[4]], [p[3], p[1], p[5]], [p[4], p[5], p[2]]])
    g = p[6:9]
    center_n = -np.linalg.solve(A, g)
    k = 1.0 + center_n @ A @ center_n
    A_n = A / k
    evals, evecs = np.linalg.eigh(A_n)
    if np.any(evals <= 0):
        raise ValueError("quadric fit is not an ellipsoid - is the orientation coverage too poor?")
    W = evecs @ np.diag(np.sqrt(evals)) @ evecs.T  # maps ellipsoid to the unit sphere (scaled units)
    hard_iron = c0 + s * center_n
    W = W / s
    radius = field_magnitude_ut
    if radius is None:
        radius = float(np.mean(np.linalg.norm(m - hard_iron, axis=1)))
    W = W * radius
    cal = (m - hard_iron) @ W.T
    rms = float(np.sqrt(np.mean((np.linalg.norm(cal, axis=1) - radius) ** 2)))
    return hard_iron, W, rms


def bootstrap_ellipsoid(readings, field_magnitude_ut: float | None = None, n_boot: int = 200, seed: int = 0):
    """Calibration uncertainty by bootstrap resampling of the tumble orientations.

    Returns ``(cross_axis_sigma_mrad (xy, xz, yz), gain_sigma_rel (x, y, z))`` - the spread of
    W_b W^-1 - 1 over resamples, i.e. how wrong the applied correction may be.
    """
    m = np.asarray(readings, dtype=float)
    _, W, _ = fit_ellipsoid(m, field_magnitude_ut)
    W_inv = np.linalg.inv(W)
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n_boot):
        _, Wb, _ = fit_ellipsoid(m[rng.integers(0, len(m), len(m))], field_magnitude_ut)
        errs.append(Wb @ W_inv - np.eye(3))
    e = np.array(errs)
    off = np.array([e[:, 0, 1], e[:, 0, 2], e[:, 1, 2]]).std(axis=1) * 1e3
    diag = np.array([e[:, 0, 0], e[:, 1, 1], e[:, 2, 2]]).std(axis=1)
    return tuple(map(float, off)), tuple(map(float, diag))


def fit_temperature_coefficient(t_s, temp_c, readings, drift_order: int = 1):
    """Least-squares temperature coefficient (uT/K) per axis from a stationary run.

    Model per axis: m(t) = sum_k c_k (t/T)^k + kappa * (T(t) - mean T).
    Returns (kappa, stderr).
    """
    t = np.asarray(t_s, dtype=float)
    T = np.asarray(temp_c, dtype=float)
    m = np.asarray(readings, dtype=float)
    tn = (t - t.mean()) / max(np.ptp(t), 1e-12)
    X = np.column_stack([tn**k for k in range(drift_order + 1)] + [T - T.mean()])
    if np.ptp(T) < 0.5:
        raise ValueError("temperature varied by < 0.5 K; the coefficient is not constrained")
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    resid = m - X @ coef
    dof = max(len(t) - X.shape[1], 1)
    sigma2 = np.sum(resid**2, axis=0) / dof
    cov_diag = np.diag(np.linalg.inv(X.T @ X))[-1]
    return coef[-1], np.sqrt(sigma2 * cov_diag)
