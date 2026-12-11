"""End-to-end analysis of a scan directory: calibration -> drift correction -> aggregation ->
differential datasets -> joint fit -> experiment-vs-simulation comparison -> ion-relevant
quantities -> (optional) systematic budget.  Writes ``report.json``, ``fit_table.csv`` and
figures into the scan directory."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import systematics as sysm
from .analysis import Dataset, FitResult, aggregate, compare_with_simulation, differential, fit_joint
from .calibration import SensorCalibration
from .config import RigConfig
from .physics import homogeneity
from .scan import ScanResult, apply_calibration, correct_drift

log = logging.getLogger(__name__)
BOHR_MHZ_PER_GAUSS = 1.399624  # mu_B / h


@dataclass
class AnalysisReport:
    fit: FitResult
    comparison: pd.DataFrame
    derived: dict
    systematics: pd.DataFrame | None
    aggregated: pd.DataFrame
    datasets: list
    drift: np.ndarray
    corrected: pd.DataFrame


def build_datasets(cfg: RigConfig, agg: pd.DataFrame) -> list[Dataset]:
    if cfg.differential:
        return [Dataset(p.name, cfg.coil.system(p.mode), differential(agg, p.plus, p.minus, p.name), offsets=False)
                for p in cfg.differential]
    # Single-state scan (no coil switching): one dataset with free offsets.
    return [Dataset("scan", cfg.coil.system("helmholtz"), agg, offsets=True)]


def derived_quantities(cfg: RigConfig, fit: FitResult) -> dict:
    """Quantities an ion-trap experiment cares about, with propagated statistical errors."""
    out = {}
    g_factor = float(cfg.ion.get("g_factor", 2.0))
    half_width_m = float(cfg.ion.get("homogeneity_half_width_mm", 0.5)) * 1e-3
    for ds in fit.datasets:
        mode = next((p.mode for p in cfg.differential if p.name == ds.name), "helmholtz")
        if mode != "helmholtz":
            continue
        b0_nom_ut = float(np.linalg.norm(ds.system.field(np.zeros((1, 3)))[0]) * 1e6)
        gname = f"{ds.name}:gain"
        val, err = fit.propagate(lambda v, g=gname, b0=b0_nom_ut: v[g] * b0)
        h = homogeneity(ds.system, (0, 0, 0), half_width_m)
        out[ds.name] = {
            "center_field_uT": val, "center_field_uT_err": err,
            "center_field_G": val / 100, "center_field_G_err": err / 100,
            "effective_current_A": fit.value(gname)[0] * cfg.coil.current_a,
            "larmor_MHz": g_factor * BOHR_MHZ_PER_GAUSS * val / 100,
            "larmor_MHz_err": g_factor * BOHR_MHZ_PER_GAUSS * err / 100,
            "homogeneity_ptp_ppm": h["ptp_rel"] * 1e6,
            "homogeneity_window_mm": 2 * half_width_m * 1e3,
            "axial_curvature_uT_per_mm2": h["d2B_dz2_T_per_m2"] * 1e6 * 1e-6 * fit.value(gname)[0],
        }
    tx = fit.value("tilt_x") if "tilt_x" in fit.names else (0.0, 0.0)
    ty = fit.value("tilt_y") if "tilt_y" in fit.names else (0.0, 0.0)
    out["scan_axis_misalignment_mrad"] = {
        "tilt_x": tx[0] * 1e3, "tilt_x_err": tx[1] * 1e3, "tilt_y": ty[0] * 1e3, "tilt_y_err": ty[1] * 1e3,
        "total": float(np.hypot(tx[0], ty[0]) * 1e3)}
    if "z0_mm" in fit.names:
        z0, z0e = fit.value("z0_mm")
        dz = -z0 / cfg.nominal.direction
        out["stage_position_of_coil_center_mm"] = {"value": dz, "err": z0e}
    return out


def default_perturbations(cfg: RigConfig, calibration: SensorCalibration | None = None) -> list:
    """Configured 1-sigma assumptions; magnetometer cross-axis and per-axis gain errors come
    from the calibration's bootstrap when available, else from the config."""
    s = cfg.systematics
    out = [sysm.stage_scale(s.get("stage_scale_rel", 2e-4)),
           sysm.coil_radius(s.get("coil_radius_mm", 0.25) * 1e-3),
           sysm.coil_separation(s.get("coil_separation_mm", 0.5) * 1e-3),
           sysm.field_scale(s.get("field_scale_rel", 5e-3))]
    cross = s.get("cross_axis_mrad", 1.0)
    cross = [cross] * 3 if np.isscalar(cross) else list(cross)
    gains = [s.get("axis_gain_rel", 1e-3)] * 3
    if calibration is not None and any(calibration.cross_axis_sigma_mrad):
        cross = list(calibration.cross_axis_sigma_mrad)
        gains = list(calibration.gain_sigma_rel)
    out += [sysm.cross_axis(p, c * 1e-3) for p, c in zip(("xy", "xz", "yz"), cross)]
    out += [sysm.axis_gain(ax, g) for ax, g in zip("xyz", gains)]
    return out


def analyze(run_dir, cfg: RigConfig, calibration: SensorCalibration | None = None, *,
            with_systematics: bool = True, drift_method: str = "linear", make_plots: bool = True) -> AnalysisReport:
    run_dir = Path(run_dir)
    result = ScanResult.load(run_dir)
    df = result.acquisitions
    if calibration is not None:
        df = apply_calibration(df, calibration)
    drift = np.zeros((len(df), 3))
    if (df["kind"] == "reference").sum() >= 2:
        df, drift = correct_drift(df, drift_method)
    agg = aggregate(df)
    datasets = build_datasets(cfg, agg)
    fit = fit_joint(datasets, z_search_mm=tuple(cfg.systematics.get("z_search_mm", (-60.0, 60.0))))
    comparison = compare_with_simulation(fit, cfg.nominal)
    derived = derived_quantities(cfg, fit)
    syst = None
    if with_systematics:
        syst = sysm.budget(datasets, fit, default_perturbations(cfg, calibration), fit_joint)
        total = syst.loc["total systematic"]
        for name, d in derived.items():
            if isinstance(d, dict) and "center_field_uT" in d:
                gain = fit.value(f"{name}:gain")[0]
                rel = total[f"{name}:gain"] / gain
                d["center_field_uT_syst"] = d["center_field_uT"] * rel
                d["center_field_G_syst"] = d["center_field_G"] * rel
                d["larmor_MHz_syst"] = d["larmor_MHz"] * rel
        if "stage_position_of_coil_center_mm" in derived:
            derived["stage_position_of_coil_center_mm"]["syst"] = float(total["z0_mm"])

    report = AnalysisReport(fit, comparison, derived, syst, agg, datasets, drift, df)
    _write(run_dir, cfg, report, calibration)
    if make_plots:
        from .plotting import plot_report
        plot_report(report, cfg, run_dir)
    return report


def _write(run_dir: Path, cfg: RigConfig, rep: AnalysisReport, calibration) -> None:
    fit = rep.fit
    table = fit.table()
    if rep.systematics is not None:
        table["systematic"] = rep.systematics.loc["total systematic"].to_numpy()
        table["total"] = np.hypot(table["stderr"], table["systematic"])
    table.to_csv(run_dir / "fit_table.csv", index=False)
    rep.aggregated.to_csv(run_dir / "aggregated.csv", index=False)
    if rep.systematics is not None:
        rep.systematics.to_csv(run_dir / "systematics.csv")
    report = {
        "config": cfg.source,
        "calibrated": calibration is not None,
        "fit": {"success": fit.success, "message": fit.message, "chi2": fit.chi2, "dof": fit.dof,
                "chi2_red": fit.chi2_red, "birge_ratio": fit.extras["birge_ratio"],
                "condition_number": fit.condition_number,
                "parameters": table.to_dict(orient="records"),
                "strong_correlations": fit.strongly_correlated(0.95)},
        "experiment_vs_simulation": rep.comparison.to_dict(orient="records"),
        "derived": rep.derived,
        "max_drift_corrected_uT": float(np.max(np.abs(rep.drift))) if rep.drift.size else 0.0,
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
