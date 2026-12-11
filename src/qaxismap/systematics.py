"""Systematic-uncertainty budget by re-analysis under perturbed assumptions.

Statistical errors from the fit only describe noise.  For each assumption the analysis
relies on (stage scale, coil radius, magnetometer calibration, ...) the whole fit is
repeated with that assumption shifted by its 1-sigma uncertainty; the parameter shifts are
the systematic contributions, combined in quadrature assuming independence.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .analysis import Dataset, FitResult


@dataclass
class Perturbation:
    """``apply(datasets) -> datasets`` implementing a +1 sigma shift of one assumption."""

    name: str
    apply: callable
    description: str = ""


def stage_scale(rel: float) -> Perturbation:
    def f(dsets):
        return [replace(d, data=d.data.assign(s_mm=d.data["s_mm"] * (1 + rel))) for d in dsets]
    return Perturbation("stage scale", f, f"lead-screw / encoder scale {rel:+.1e}")


def coil_radius(delta_m: float) -> Perturbation:
    def f(dsets):
        return [replace(d, system=replace(d.system, coils=tuple(replace(c, radius=c.radius + delta_m)
                                                                  for c in d.system.coils))) for d in dsets]
    return Perturbation("coil radius", f, f"mean winding radius {delta_m * 1e3:+.2f} mm")


def coil_separation(delta_m: float) -> Perturbation:
    def f(dsets):
        out = []
        for d in dsets:
            coils = []
            for c in d.system.coils:
                n = np.asarray(c.axis, float) / np.linalg.norm(c.axis)
                side = np.sign(np.dot(np.asarray(c.center, float), n)) or 1.0
                coils.append(replace(c, center=tuple(np.asarray(c.center, float) + side * n * delta_m / 2)))
            out.append(replace(d, system=replace(d.system, coils=tuple(coils))))
        return out
    return Perturbation("coil separation", f, f"coil separation {delta_m * 1e3:+.2f} mm")


def field_scale(rel: float) -> Perturbation:
    def f(dsets):
        cols = ["bx", "by", "bz", "ex", "ey", "ez"]
        return [replace(d, data=d.data.assign(**{c: d.data[c] * (1 + rel) for c in cols})) for d in dsets]
    return Perturbation("magnetometer scale", f, f"absolute field scale {rel:+.1e}")


def cross_axis(pair: str, eps: float) -> Perturbation:
    """Symmetric cross-axis error between two sensor axes (``pair`` in "xy", "xz", "yz"),
    the form of residual error a symmetric soft-iron correction leaves behind."""
    a, b = f"b{pair[0]}", f"b{pair[1]}"

    def f(dsets):
        out = []
        for d in dsets:
            va, vb = d.data[a].to_numpy(), d.data[b].to_numpy()
            out.append(replace(d, data=d.data.assign(**{a: va + eps * vb, b: vb + eps * va})))
        return out
    return Perturbation(f"cross-axis {pair}", f, f"{pair} calibration {eps * 1e3:+.2f} mrad")


def axis_gain(axis: str, rel: float) -> Perturbation:
    c, e = f"b{axis}", f"e{axis}"

    def f(dsets):
        return [replace(d, data=d.data.assign(**{c: d.data[c] * (1 + rel), e: d.data[e] * (1 + rel)})) for d in dsets]
    return Perturbation(f"gain {axis}", f, f"relative {axis}-axis gain {rel:+.1e}")


def budget(datasets: list[Dataset], baseline: FitResult, perturbations: list[Perturbation], fit,
           **fit_kw) -> pd.DataFrame:
    """Rows: perturbation; columns: shift of each fitted parameter.  Adds 'total systematic'
    (quadrature sum) and 'statistical' rows."""
    rows = {}
    for p in perturbations:
        r = fit(p.apply(datasets), initial=baseline.model, **fit_kw)
        rows[f"{p.name} ({p.description})"] = r.values - baseline.values
    df = pd.DataFrame(rows, index=baseline.names).T
    df.loc["total systematic"] = np.sqrt((df**2).sum(axis=0))
    df.loc["statistical"] = baseline.stderr
    return df
