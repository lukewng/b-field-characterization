"""Run a complete simulated campaign (calibration + scan) from a rig configuration."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .calibration import SensorCalibration, bootstrap_ellipsoid, fit_ellipsoid, fit_temperature_coefficient
from .config import RigConfig
from .hardware.sim import SensorImperfections, SimulatedRig
from .model import ProbeModel
from .scan import Scanner, ScanResult


def build_rig(cfg: RigConfig, seed: int | None = None) -> SimulatedRig:
    sim = cfg.simulation
    truth = ProbeModel(**sim.get("true_probe", {}))
    systems = cfg.state_systems(sim.get("true_currents"))
    if not cfg.scan.states:
        systems = cfg.coil.system("helmholtz", sim.get("true_currents", {}).get("helmholtz"))
    imp = SensorImperfections(**sim.get("imperfections", {}))
    return SimulatedRig(systems, truth, imp, seed=sim.get("seed") if seed is None else seed)


def simulated_calibration(rig: SimulatedRig, ambient_ut, *, known_magnitude: bool = True,
                          warmup_k: float = 3.0) -> SensorCalibration:
    """Tumble calibration in the ambient field, then a stationary warm-up run for kappa."""
    magnitude = float(np.linalg.norm(ambient_ut)) if known_magnitude else None
    tumble = rig.probe.rotate_in_uniform_field(ambient_ut)
    hard, W, rms = fit_ellipsoid(tumble, magnitude)
    cross_sigma, gain_sigma = bootstrap_ellipsoid(tumble, magnitude)
    # Temperature run: hold position, ramp the probe temperature (e.g. a heater on the mount).
    probe = rig.probe
    t, temp, m = [], [], []
    t0_c = probe.temp_c
    for i in range(120):
        probe.temp_c = t0_c + warmup_k * i / 119
        data, tc = probe.acquire(50)
        t.append(rig.now())
        temp.append(tc)
        m.append(data.mean(axis=0))
    probe.temp_c = t0_c
    m_cal = (np.array(m) - hard) @ W.T
    kappa, kerr = fit_temperature_coefficient(np.array(t), np.array(temp), m_cal)
    return SensorCalibration(hard_iron_ut=hard, soft_iron_inv=W, kappa_ut_per_k=kappa, kappa_stderr=kerr,
                             t_ref_c=rig.truth.t_ref_c, ellipsoid_rms_residual=rms,
                             cross_axis_sigma_mrad=cross_sigma, gain_sigma_rel=gain_sigma)


def run_simulated_campaign(cfg: RigConfig, out_dir,
                           seed: int | None = None) -> tuple[Path, SensorCalibration, SimulatedRig]:
    rig = build_rig(cfg, seed)
    cal = simulated_calibration(rig, cfg.simulation.get("ambient_field_uT", [18.0, 4.0, -38.0]))
    result: ScanResult = Scanner(rig.stage, rig.probe, cfg.scan, driver=rig.driver, now=rig.now,
                                 sleep=rig.clock.advance).run()
    result.metadata["simulated_truth"] = rig.truth.to_dict()
    result.metadata["simulated_currents"] = cfg.simulation.get("true_currents")
    out = result.save(out_dir)
    cal.to_json(out / "calibration.json")
    return out, cal, rig
