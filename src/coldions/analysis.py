"""From a drift-corrected scan to fitted coil parameters and an experiment-vs-simulation report.

Uncertainties
-------------
* Each position's field is the mean of its acquisitions.  Its error is the larger of the
  propagated burst standard errors and the scatter between repeated visits (which captures
  backlash, residual drift and anything else that changes between visits), with a floor at
  the sensor quantisation.
* Stage position error enters through the effective-variance method,
  sigma_eff^2 = sigma_B^2 + (dB/ds)^2 sigma_s^2, iterated with the fit.
* Parameter covariance comes from the Jacobian at the optimum and is inflated by the Birge
  ratio sqrt(chi2/dof) when that exceeds one.  Derived quantities are propagated with
  numerical gradients through the full covariance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .constants import AK09918_QUANT_RMS_UT
from .model import PARAM_NAMES, PARAM_UNITS, ProbeModel
from .physics import CoilSystem

DEFAULT_FREE = PARAM_NAMES
DEFAULT_BOUNDS = {
    "gain": (0.2, 5.0), "x0_mm": (-15, 15), "y0_mm": (-15, 15), "z0_mm": (-100, 100),
    "tilt_x": (-0.3, 0.3), "tilt_y": (-0.3, 0.3), "rot_a": (-0.5, 0.5), "rot_b": (-0.5, 0.5),
    "off_x": (-2000, 2000), "off_y": (-2000, 2000), "off_z": (-2000, 2000),
}


def aggregate(df: pd.DataFrame, position_sigma_mm: float = 0.002) -> pd.DataFrame:
    """Combine repeated visits of each scan point."""
    pts = df[df["kind"] == "point"].copy()
    if "state" not in pts:
        pts["state"] = ""
    pts["state"] = pts["state"].fillna("")
    out = []
    for (state, target), g in pts.groupby(["state", "target_mm"]):
        m = g[["bx", "by", "bz"]].to_numpy()
        sem = g[["sx", "sy", "sz"]].to_numpy() / np.sqrt(g["n"].to_numpy())[:, None]
        r = len(g)
        stat = np.sqrt(np.sum(sem**2, axis=0)) / r
        scatter = m.std(axis=0, ddof=1) / np.sqrt(r) if r > 1 else np.zeros(3)
        # With >= 3 visits the visit-to-visit scatter is a usable error estimate and catches
        # non-white effects; with 2 it is too noisy (and max() would bias errors upward).
        err = np.maximum(stat, scatter) if r >= 3 else stat
        err = np.maximum(err, AK09918_QUANT_RMS_UT / np.sqrt(g["n"].sum()))
        enc = g["encoder_mm"].to_numpy()
        row = dict(state=state, target_mm=target, s_mm=enc.mean(),
                   s_err_mm=np.hypot(position_sigma_mm, enc.std(ddof=1) / np.sqrt(r) if r > 1 else 0.0),
                   bx=m[:, 0].mean(), by=m[:, 1].mean(), bz=m[:, 2].mean(),
                   ex=err[0], ey=err[1], ez=err[2], visits=r, temp_c=g["temp_c"].mean(),
                   scatter_x=scatter[0], scatter_y=scatter[1], scatter_z=scatter[2])
        if "pass_idx" in g and g["pass_idx"].nunique() > 1:
            fwd = g[g["pass_idx"] % 2 == 0][["bx", "by", "bz"]].mean().to_numpy()
            rev = g[g["pass_idx"] % 2 == 1][["bx", "by", "bz"]].mean().to_numpy()
            row.update(dict(hyst_bx=fwd[0] - rev[0], hyst_by=fwd[1] - rev[1], hyst_bz=fwd[2] - rev[2]))
        out.append(row)
    return pd.DataFrame(out).sort_values(["state", "s_mm"]).reset_index(drop=True)


def differential(agg: pd.DataFrame, plus: str, minus: str, name: str | None = None) -> pd.DataFrame:
    """Half-difference (plus - minus) / 2 of two coil states at each position.

    Offsets, the ambient field and (with AB/BA ordering) linear drift cancel exactly, leaving
    only the coil field.  Errors add in quadrature.
    """
    a = agg[agg["state"] == plus].set_index("target_mm")
    b = agg[agg["state"] == minus].set_index("target_mm")
    common = a.index.intersection(b.index)
    if len(common) == 0:
        raise ValueError(f"no common positions for states {plus!r} and {minus!r}")
    a, b = a.loc[common], b.loc[common]
    out = pd.DataFrame({
        "state": name or f"({plus}-{minus})/2",
        "target_mm": common,
        "s_mm": 0.5 * (a["s_mm"] + b["s_mm"]).to_numpy(),
        "s_err_mm": np.hypot(a["s_err_mm"], b["s_err_mm"]).to_numpy() / np.sqrt(2),
    })
    for c, e in (("bx", "ex"), ("by", "ey"), ("bz", "ez")):
        out[c] = 0.5 * (a[c] - b[c]).to_numpy()
        out[e] = 0.5 * np.hypot(a[e], b[e]).to_numpy()
    out["visits"] = np.minimum(a["visits"], b["visits"]).to_numpy()
    return out.sort_values("s_mm").reset_index(drop=True)


GEOMETRY = ("x0_mm", "y0_mm", "z0_mm", "tilt_x", "tilt_y", "rot_a", "rot_b")


@dataclass
class Dataset:
    """One scan configuration entering a joint fit.

    ``system`` is the field model of this configuration (for a differential dataset, the
    field of the *plus* state); ``offsets`` says whether constant sensor-frame offsets are
    free (True for single-state data, False for differential data where they cancel).
    """

    name: str
    system: CoilSystem
    data: pd.DataFrame
    offsets: bool = True


@dataclass
class FitResult:
    model: ProbeModel                 # geometry (+ gain/offsets of the first dataset)
    names: tuple
    values: np.ndarray
    stderr: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    datasets: list
    residuals: dict                   # dataset name -> (N, 3) data - model (uT)
    sigma_eff: dict
    gains: dict
    offsets: dict
    success: bool
    message: str
    condition_number: float
    extras: dict = field(default_factory=dict)

    @property
    def chi2_red(self) -> float:
        return self.chi2 / max(self.dof, 1)

    @property
    def corr(self) -> np.ndarray:
        d = np.sqrt(np.diag(self.cov))
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.cov / np.outer(d, d)

    def strongly_correlated(self, threshold: float = 0.95):
        c = self.corr
        n = self.names
        return [(n[i], n[j], float(c[i, j])) for i in range(len(n)) for j in range(i + 1, len(n))
                if abs(c[i, j]) > threshold]

    def value(self, name: str) -> tuple[float, float]:
        k = self.names.index(name)
        return float(self.values[k]), float(self.stderr[k])

    def table(self) -> pd.DataFrame:
        units = dict(zip(PARAM_NAMES, PARAM_UNITS))
        unit = [units.get(n.split(":")[-1], "") for n in self.names]
        return pd.DataFrame({"parameter": self.names, "value": self.values, "stderr": self.stderr, "unit": unit})

    def model_for(self, dataset_name: str) -> ProbeModel:
        off = self.offsets.get(dataset_name, (0.0, 0.0, 0.0))
        return ProbeModel(**{**self.model.to_dict(), "gain": self.gains[dataset_name],
                             "off_x": off[0], "off_y": off[1], "off_z": off[2]})

    def propagate(self, func, eps: float = 1e-6):
        """Value and standard error of ``func(values_by_name: dict)`` (a scalar)."""
        v0 = dict(zip(self.names, self.values))
        f0 = func(v0)
        grad = np.zeros(len(self.names))
        for i, n in enumerate(self.names):
            h = eps * max(1.0, abs(v0[n]))
            grad[i] = (func({**v0, n: v0[n] + h}) - f0) / h
        return float(f0), float(np.sqrt(grad @ self.cov @ grad))


def _initial_z0(ds: Dataset, base: ProbeModel, z_range, n_grid=241) -> float:
    """Grid over the axial offset; gain (and offsets) by linear least squares at each node."""
    s = ds.data["s_mm"].to_numpy()
    b = ds.data[["bx", "by", "bz"]].to_numpy()
    w = 1 / ds.data[["ex", "ey", "ez"]].to_numpy().T.ravel()
    best_z, best_cost = 0.0, np.inf
    for z0 in np.linspace(*z_range, n_grid):
        m = ProbeModel(**{**base.to_dict(), "z0_mm": z0, "gain": 1.0, "off_x": 0, "off_y": 0, "off_z": 0})
        f = m.predict(ds.system, s)
        cols = [f.T.ravel()]
        if ds.offsets:
            for k in range(3):
                c = np.zeros(3 * len(s))
                c[k * len(s):(k + 1) * len(s)] = 1.0
                cols.append(c)
        A = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(A * w[:, None], b.T.ravel() * w, rcond=None)
        cost = np.sum(((A @ coef - b.T.ravel()) * w) ** 2)
        if cost < best_cost:
            best_z, best_cost = z0, cost
    return best_z


def fit_joint(datasets: list[Dataset], initial: ProbeModel | None = None, geometry=GEOMETRY,
              bounds: dict | None = None, iterations: int = 3, z_search_mm=(-60.0, 60.0),
              gain_guess: float = 1.0) -> FitResult:
    """Joint fit of several scan configurations sharing the probe geometry.

    Free parameters: the shared ``geometry`` (subset of x0, y0, z0, tilts, rotations), one
    gain per dataset and, for datasets with ``offsets=True``, three offsets each.
    """
    bnds = {**DEFAULT_BOUNDS, **(bounds or {})}
    base = initial or ProbeModel()
    if initial is None and "z0_mm" in geometry:
        # Seed z0 from the configuration whose field varies most along the scan.
        def structure(ds):
            mag = np.linalg.norm(ds.data[["bx", "by", "bz"]].to_numpy(), axis=1)
            return np.ptp(mag) / max(np.mean(mag), 1e-12)
        seed_ds = max(datasets, key=structure)
        base = ProbeModel(**{**base.to_dict(), "z0_mm": _initial_z0(seed_ds, base, z_search_mm)})

    names, x0, lo, hi = [], [], [], []
    for g in geometry:
        names.append(g)
        x0.append(getattr(base, g))
        lo.append(bnds[g][0])
        hi.append(bnds[g][1])
    for ds in datasets:
        names.append(f"{ds.name}:gain")
        x0.append(base.gain if initial else gain_guess)
        lo.append(bnds["gain"][0])
        hi.append(bnds["gain"][1])
        if ds.offsets:
            for ax in "xyz":
                names.append(f"{ds.name}:off_{ax}")
                x0.append(float(ds.data[f"b{ax}"].mean()) if initial is None else getattr(base, f"off_{ax}"))
                lo.append(bnds[f"off_{ax}"][0])
                hi.append(bnds[f"off_{ax}"][1])
    names = tuple(names)
    lo, hi = np.array(lo, float), np.array(hi, float)
    x = np.clip(np.array(x0, float), lo + 1e-9, hi - 1e-9)

    def unpack(xx):
        v = dict(zip(names, xx))
        geo = ProbeModel(**{**base.to_dict(), **{g: v[g] for g in geometry}})
        per = {}
        for ds in datasets:
            off = tuple(v.get(f"{ds.name}:off_{ax}", 0.0) for ax in "xyz")
            per[ds.name] = ProbeModel(**{**geo.to_dict(), "gain": v[f"{ds.name}:gain"],
                                         "off_x": off[0], "off_y": off[1], "off_z": off[2]})
        return geo, per

    arrays = []
    for ds in datasets:
        d = ds.data
        arrays.append((d["s_mm"].to_numpy(), d[["bx", "by", "bz"]].to_numpy(),
                       d[["ex", "ey", "ez"]].to_numpy(),
                       d["s_err_mm"].to_numpy() if "s_err_mm" in d else np.zeros(len(d))))
    sigmas = [a[2].copy() for a in arrays]

    def residuals(xx):
        _, per = unpack(xx)
        return np.concatenate([((per[ds.name].predict(ds.system, s) - b) / sig).ravel()
                               for ds, (s, b, _, _), sig in zip(datasets, arrays, sigmas)])

    for it in range(max(1, iterations) + 1):
        res = least_squares(residuals, x, bounds=(lo, hi), x_scale="jac", method="trf",
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
        x = res.x
        if it == iterations:
            break
        _, per = unpack(x)
        for k, (ds, (s, _, sb, se)) in enumerate(zip(datasets, arrays)):
            m, h = per[ds.name], 1e-3
            dbds = (m.predict(ds.system, s + h) - m.predict(ds.system, s - h)) / (2 * h)
            sigmas[k] = np.sqrt(sb**2 + (dbds * se[:, None]) ** 2)

    J = res.jac
    chi2 = float(np.sum(res.fun**2))
    dof = res.fun.size - len(names)
    _, S, Vt = np.linalg.svd(J, full_matrices=False)
    cond = float(S[0] / S[-1]) if S[-1] > 0 else np.inf
    s_inv2 = np.where(S > S[0] * 1e-13, 1 / S**2, 0.0)
    cov = (Vt.T * s_inv2) @ Vt
    birge2 = max(1.0, chi2 / max(dof, 1))
    cov = cov * birge2
    geo, per = unpack(x)
    resid = {ds.name: b - per[ds.name].predict(ds.system, s) for ds, (s, b, _, _) in zip(datasets, arrays)}
    first = per[datasets[0].name]
    return FitResult(model=first, names=names, values=x, stderr=np.sqrt(np.diag(cov)), cov=cov, chi2=chi2,
                     dof=dof, datasets=datasets, residuals=resid,
                     sigma_eff={ds.name: sg for ds, sg in zip(datasets, sigmas)},
                     gains={ds.name: per[ds.name].gain for ds in datasets},
                     offsets={ds.name: (per[ds.name].off_x, per[ds.name].off_y, per[ds.name].off_z)
                              for ds in datasets if ds.offsets},
                     success=bool(res.success), message=str(res.message), condition_number=cond,
                     extras={"birge_ratio": float(np.sqrt(birge2))})


def fit_scan(system: CoilSystem, data: pd.DataFrame, initial: ProbeModel | None = None, **kw) -> FitResult:
    """Single-configuration fit with free offsets (the original lab workflow)."""
    return fit_joint([Dataset("scan", system, data, offsets=True)], initial=initial, **kw)


def compare_with_simulation(fit: FitResult, nominal: ProbeModel) -> pd.DataFrame:
    """Experiment vs. simulation for every dataset: residuals of the *design* model (nominal
    geometry, unit gain, no free parameters) against those of the fitted model."""
    rows = []
    for ds in fit.datasets:
        s = ds.data["s_mm"].to_numpy()
        b = ds.data[["bx", "by", "bz"]].to_numpy()
        sig = fit.sigma_eff[ds.name]
        r_nom = b - nominal.predict(ds.system, s)
        if ds.offsets:  # the design model cannot know the ambient field/sensor offset
            r_nom = r_nom - r_nom.mean(axis=0)
        r_fit = fit.residuals[ds.name]
        rows.append({"dataset": ds.name, "points": len(s),
                     "design_rms_uT": float(np.sqrt(np.mean(r_nom**2))),
                     "design_chi2_red": float(np.mean((r_nom / sig) ** 2)),
                     "fit_rms_uT": float(np.sqrt(np.mean(r_fit**2))),
                     "fit_chi2_red": float(np.mean((r_fit / sig) ** 2)),
                     "max_abs_field_uT": float(np.max(np.linalg.norm(b, axis=1)))})
    return pd.DataFrame(rows)


def peak_position(model: ProbeModel, system: CoilSystem, s_lo=-50.0, s_hi=75.0) -> float:
    """Stage coordinate (mm) at which the sensor passes closest to the field maximum along its path."""
    s = np.linspace(s_lo, s_hi, 2501)
    mag = np.linalg.norm(system.field(model.sensor_positions_m(s)), axis=1)
    i = int(np.argmax(mag))
    lo, hi = max(i - 1, 0), min(i + 1, len(s) - 1)
    ss = np.linspace(s[lo], s[hi], 401)
    return float(ss[np.argmax(np.linalg.norm(system.field(model.sensor_positions_m(ss)), axis=1))])


def center_field_ut(model: ProbeModel, system: CoilSystem) -> float:
    """|B| at the coil-system origin (the nominal ion position) implied by the fitted gain, in uT."""
    return float(model.gain * np.linalg.norm(system.field(np.zeros((1, 3)))[0]) * 1e6)


def allan_deviation(x, rate_hz: float, taus=None):
    """Overlapping Allan deviation of a uniformly sampled series ``x``.

    Returns (tau_s, adev).  For white noise adev ~ tau^-1/2; the minimum tells you the
    useful averaging time per scan point before drift dominates.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if taus is None:
        m_list = np.unique(np.logspace(0, np.log10(max(n // 3, 1)), 40).astype(int))
    else:
        m_list = np.unique(np.maximum(1, np.round(np.asarray(taus) * rate_hz).astype(int)))
    cs = np.concatenate([[0.0], np.cumsum(x)])
    tau, adev = [], []
    for m in m_list:
        if 2 * m >= n:
            break
        avg = (cs[m:] - cs[:-m]) / m          # all overlapping m-averages
        d = avg[m:] - avg[:-m]
        tau.append(m / rate_hz)
        adev.append(np.sqrt(0.5 * np.mean(d**2)))
    return np.array(tau), np.array(adev)
