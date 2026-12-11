"""Forward model linking stage position to the field the magnetometer reports.

For stage coordinate ``s`` (mm) the sensor sits at

    p(s) = p0 + s * u(tx, ty)                     (coil frame, mm)

where ``p0`` is the sensor position at s = 0 and ``u`` is the scan direction, nominally the
coil axis, tilted by small angles ``tx``, ``ty``.  The magnetometer reports (uT)

    m(s, T) = g * R(ra, rb, rc) . B_coil(p(s)) + o + kappa * (T - T_ref)

* ``g`` absorbs the coil current and the sensor gain (they are degenerate for a single scan).
* ``R`` is the sensor orientation relative to the coil frame.  Roll about the coil axis
  ``rc`` is degenerate with the azimuth of the lateral offset for an axisymmetric coil, so it
  is fixed (0) by convention unless the coil system breaks the symmetry.
* ``o`` absorbs the sensor offset *and* the ambient field (lab background rotated into the
  sensor frame); these cannot be separated without rotating the sensor.
* ``kappa`` is the sensor temperature coefficient, measured separately (calibration.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np

from .physics import CoilSystem, rotation_matrix

PARAM_NAMES = ("gain", "x0_mm", "y0_mm", "z0_mm", "tilt_x", "tilt_y", "rot_a", "rot_b", "off_x", "off_y", "off_z")
PARAM_UNITS = ("", "mm", "mm", "mm", "rad", "rad", "rad", "rad", "uT", "uT", "uT")


@dataclass
class ProbeModel:
    """Parameters of the measurement model (see module docstring)."""

    gain: float = 1.0
    x0_mm: float = 0.0
    y0_mm: float = 0.0
    z0_mm: float = 0.0
    tilt_x: float = 0.0
    tilt_y: float = 0.0
    rot_a: float = 0.0
    rot_b: float = 0.0
    off_x: float = 0.0
    off_y: float = 0.0
    off_z: float = 0.0
    rot_c: float = 0.0
    direction: float = 1.0
    kappa_ut_per_k: tuple = (0.0, 0.0, 0.0)
    t_ref_c: float = 25.0
    extra: dict = field(default_factory=dict)

    # -- vector <-> dataclass -----------------------------------------------------------------
    def vector(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in PARAM_NAMES], dtype=float)

    def with_vector(self, v) -> ProbeModel:
        d = asdict(self)
        d.update(dict(zip(PARAM_NAMES, map(float, v))))
        return ProbeModel(**d)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    # -- geometry --------------------------------------------------------------------------
    def scan_direction(self) -> np.ndarray:
        return rotation_matrix(self.tilt_x, self.tilt_y, 0.0) @ np.array([0.0, 0.0, self.direction])

    def sensor_positions_m(self, s_mm) -> np.ndarray:
        s = np.asarray(s_mm, dtype=float)
        p0 = np.array([self.x0_mm, self.y0_mm, self.z0_mm])
        return (p0 + s[:, None] * self.scan_direction()) * 1e-3

    def rotation(self) -> np.ndarray:
        return rotation_matrix(self.rot_a, self.rot_b, self.rot_c)

    # -- prediction -------------------------------------------------------------------------
    def predict(self, system: CoilSystem, s_mm, temp_c=None) -> np.ndarray:
        """Expected sensor reading (uT), shape (len(s), 3)."""
        b_lab_ut = system.field(self.sensor_positions_m(s_mm)) * 1e6
        m = self.gain * b_lab_ut @ self.rotation().T + np.array([self.off_x, self.off_y, self.off_z])
        if temp_c is not None:
            dt = np.asarray(temp_c, dtype=float) - self.t_ref_c
            m = m + np.nan_to_num(dt)[:, None] * np.asarray(self.kappa_ut_per_k)
        return m
