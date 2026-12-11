"""Magnetostatic models of quantization-axis coils.

The field of a circular current filament is evaluated exactly with complete elliptic
integrals (Smythe, *Static and Dynamic Electricity*, 7.10).  A real coil is modelled as a
rectangular winding pack discretised into ``n_radial x n_axial`` filaments, and an
arbitrary set of coils (Helmholtz / anti-Helmholtz pairs, compensation coils) plus a
uniform background field forms a :class:`CoilSystem`.

All lengths are in metres, currents in amperes and fields in tesla unless stated.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi


def loop_field_cylindrical(radius: float, current: float, rho, z):
    """Field of a single circular loop centred at the origin in the z = 0 plane.

    Parameters
    ----------
    radius, current : loop radius (m) and current (A).
    rho, z : array-like cylindrical coordinates of the field points (m).

    Returns
    -------
    (B_rho, B_z) in tesla, with the shapes of ``rho`` and ``z`` broadcast together.
    """
    a = float(radius)
    rho, z = np.broadcast_arrays(np.asarray(rho, dtype=float), np.asarray(z, dtype=float))
    rho = np.abs(rho)
    alpha2 = (a - rho) ** 2 + z**2
    beta2 = (a + rho) ** 2 + z**2
    beta = np.sqrt(beta2)
    m = np.clip(4.0 * a * rho / beta2, 0.0, 1.0 - 1e-15)  # parameter k^2
    K, E = ellipk(m), ellipe(m)
    c = MU0 * current / (2.0 * np.pi)

    with np.errstate(divide="ignore", invalid="ignore"):
        bz = c / beta * (K + (a**2 - rho**2 - z**2) / alpha2 * E)
        brho = c * z / (rho * beta) * (-K + (a**2 + rho**2 + z**2) / alpha2 * E)

    # Close to the axis the B_rho expression is 0/0; use the paraxial expansion
    # B_rho = -(rho/2) dBz/dz with Bz(0, z) = mu0 I a^2 / (2 (a^2 + z^2)^{3/2}).
    near_axis = rho < 1e-9 * a
    if np.any(near_axis):
        zz = z[near_axis]
        brho = np.where(near_axis, 0.0, brho)
        brho[near_axis] = rho[near_axis] * 3.0 * MU0 * current * a**2 * zz / (4.0 * (a**2 + zz**2) ** 2.5)
        bz = np.where(near_axis, 0.0, bz)
        bz[near_axis] = MU0 * current * a**2 / (2.0 * (a**2 + zz**2) ** 1.5)
    return brho, bz


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("axis must be non-zero")
    return v / n


@dataclass(frozen=True)
class Coil:
    """A solenoidal winding pack with rectangular cross-section.

    ``radius`` is the mean winding radius, ``length`` the axial extent and ``thickness`` the
    radial build of the winding.  ``n_turns`` turns carry ``current`` each.  The pack is
    discretised into ``n_radial * n_axial`` filaments, each carrying the current of
    ``n_turns / (n_radial * n_axial)`` turns.
    """

    radius: float
    n_turns: int
    current: float = 1.0
    center: tuple = (0.0, 0.0, 0.0)
    axis: tuple = (0.0, 0.0, 1.0)
    length: float = 0.0
    thickness: float = 0.0
    n_radial: int = 1
    n_axial: int = 1

    def filaments(self):
        """Return (radii, axial offsets, current per filament)."""
        nr, nz = max(1, self.n_radial), max(1, self.n_axial)
        dr = self.thickness / nr
        dz = self.length / nz
        radii = self.radius + (np.arange(nr) - (nr - 1) / 2) * dr
        offsets = (np.arange(nz) - (nz - 1) / 2) * dz
        r, o = np.meshgrid(radii, offsets, indexing="ij")
        i_fil = self.current * self.n_turns / (nr * nz)
        return r.ravel(), o.ravel(), i_fil

    def field(self, points) -> np.ndarray:
        """Field (T) at ``points`` of shape (..., 3) in the lab frame."""
        p = np.asarray(points, dtype=float)
        n = _unit(self.axis)
        rel = p - np.asarray(self.center, dtype=float)
        zc = rel @ n
        perp = rel - zc[..., None] * n
        rho = np.linalg.norm(perp, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            e_rho = np.where(rho[..., None] > 0, perp / rho[..., None], 0.0)
        brho = np.zeros_like(rho)
        bz = np.zeros_like(rho)
        radii, offsets, i_fil = self.filaments()
        for a, off in zip(radii, offsets):
            br_i, bz_i = loop_field_cylindrical(a, i_fil, rho, zc - off)
            brho += br_i
            bz += bz_i
        return brho[..., None] * e_rho + bz[..., None] * n

    def with_current(self, current: float) -> Coil:
        return replace(self, current=current)


@dataclass(frozen=True)
class CoilSystem:
    """A set of coils plus a uniform background field (T, lab frame)."""

    coils: tuple = ()
    background: tuple = (0.0, 0.0, 0.0)
    name: str = "coil system"

    def field(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=float)
        b = np.broadcast_to(np.asarray(self.background, dtype=float), p.shape).copy()
        for coil in self.coils:
            b += coil.field(p)
        return b

    def scaled(self, factor: float) -> CoilSystem:
        """All coil currents multiplied by ``factor`` (background unchanged)."""
        return replace(self, coils=tuple(c.with_current(c.current * factor) for c in self.coils))

    def with_background(self, background) -> CoilSystem:
        return replace(self, background=tuple(np.asarray(background, dtype=float)))


def coil_pair(radius: float, n_turns: int, current: float, separation: float | None = None, *,
              anti: bool = False, center=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0),
              length: float = 0.0, thickness: float = 0.0, n_radial: int = 1, n_axial: int = 1,
              background=(0.0, 0.0, 0.0), name: str | None = None) -> CoilSystem:
    """Helmholtz (``anti=False``) or anti-Helmholtz pair.  ``separation`` defaults to the radius."""
    d = radius if separation is None else separation
    n = _unit(axis)
    c = np.asarray(center, dtype=float)
    kw = dict(radius=radius, n_turns=n_turns, axis=tuple(n), length=length, thickness=thickness,
              n_radial=n_radial, n_axial=n_axial)
    coils = (Coil(current=current, center=tuple(c - n * d / 2), **kw),
             Coil(current=-current if anti else current, center=tuple(c + n * d / 2), **kw))
    return CoilSystem(coils=coils, background=tuple(background),
                      name=name or ("anti-Helmholtz pair" if anti else "Helmholtz pair"))


def helmholtz_center_field(radius: float, n_turns: int, current: float) -> float:
    """Analytic centre field of an ideal (thin) Helmholtz pair, in tesla."""
    return (4.0 / 5.0) ** 1.5 * MU0 * n_turns * current / radius


def biot_savart_loop(radius: float, current: float, points, n_segments: int = 4000) -> np.ndarray:
    """Brute-force Biot-Savart integration for a loop in the z = 0 plane (used to verify
    :func:`loop_field_cylindrical`)."""
    phi = np.linspace(0, 2 * np.pi, n_segments, endpoint=False)
    dphi = 2 * np.pi / n_segments
    src = np.stack([radius * np.cos(phi), radius * np.sin(phi), np.zeros_like(phi)], -1)
    dl = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], -1) * radius * dphi
    p = np.atleast_2d(np.asarray(points, dtype=float))
    r = p[:, None, :] - src[None, :, :]
    rn = np.linalg.norm(r, axis=-1)[..., None]
    return MU0 * current / (4 * np.pi) * np.sum(np.cross(dl[None], r) / rn**3, axis=1)


def axial_profile(system: CoilSystem, z, axis=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Field along a line ``origin + z * axis``; returns shape (len(z), 3)."""
    n = _unit(axis)
    pts = np.asarray(origin, dtype=float) + np.asarray(z, dtype=float)[:, None] * n
    return system.field(pts)


def homogeneity(system: CoilSystem, center, half_width: float, axis=(0.0, 0.0, 1.0), n: int = 201) -> dict:
    """Field magnitude statistics along +-``half_width`` of ``axis`` through ``center``.

    Returns the centre field, peak-to-peak relative variation and the first and second
    axial derivatives of |B| at the centre - the quantities that set ion Zeeman-shift
    systematics when the ion moves along the trap axis.
    """
    z = np.linspace(-half_width, half_width, n)
    b = axial_profile(system, z, axis=axis, origin=center)
    mag = np.linalg.norm(b, axis=1)
    b0 = mag[n // 2]
    h = z[1] - z[0]
    d1 = (mag[n // 2 + 1] - mag[n // 2 - 1]) / (2 * h)
    d2 = (mag[n // 2 + 1] - 2 * b0 + mag[n // 2 - 1]) / h**2
    return {"B0_T": float(b0), "ptp_rel": float(np.ptp(mag) / b0), "dB_dz_T_per_m": float(d1),
            "d2B_dz2_T_per_m2": float(d2)}


def rotation_matrix(a: float, b: float, c: float) -> np.ndarray:
    """Rotation R = Rz(c) Ry(b) Rx(a) from three angles in radians."""
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx
