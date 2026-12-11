"""Command-line interface: ``qaxismap {simulate,scan,analyze,tumble,noise}``."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np


def _progress(i, n, row):
    sys.stdout.write(f"\r[{i:4d}/{n}] {row['kind']:9s} {row['target_mm']:7.3f} mm  "
                     f"B=({row['bx']:8.2f},{row['by']:8.2f},{row['bz']:8.2f}) uT")
    sys.stdout.flush()
    if i == n:
        sys.stdout.write("\n")


def cmd_simulate(a):
    from .config import load_config
    from .pipeline import analyze
    from .simulate import run_simulated_campaign

    cfg = load_config(a.config)
    out, cal, rig = run_simulated_campaign(cfg, a.out, seed=a.seed)
    print(f"simulated scan written to {out} ({rig.now() / 60:.1f} min of virtual lab time)")
    if not a.no_analysis:
        rep = analyze(out, cfg, cal, with_systematics=not a.no_systematics)
        _print_report(rep)


def cmd_scan(a):
    from .config import load_config
    from .hardware.kinesis import KDC101Stage
    from .hardware.probe import SerialFieldProbe
    from .hardware.supply import SCPICoilDriver

    cfg = load_config(a.config)
    st, pr, dr = cfg.stage, cfg.probe, cfg.driver
    with KDC101Stage(str(st["serial"]), backlash_mm=st.get("backlash_mm", 0.05), min_mm=st.get("min_mm", 0.0),
                     max_mm=st.get("max_mm", 25.0)) as stage, \
            SerialFieldProbe(a.probe_port or pr["port"], pr.get("baudrate", 115200)) as probe:
        driver = None
        if cfg.scan.states:
            driver = SCPICoilDriver(dr["port"], dr["states"], settle_s=dr.get("settle_s", 0.5))
        try:
            from .scan import Scanner
            result = Scanner(stage, probe, cfg.scan, driver=driver, progress=_progress).run()
        finally:
            if driver is not None:
                driver.close()
    out = result.save(a.out)
    print(f"saved {len(result.acquisitions)} acquisitions to {out}")


def cmd_analyze(a):
    from .calibration import SensorCalibration
    from .config import load_config
    from .pipeline import analyze

    cfg = load_config(a.config)
    cal_path = Path(a.calibration) if a.calibration else Path(a.run) / "calibration.json"
    cal = SensorCalibration.from_json(cal_path) if cal_path.exists() else None
    if cal is None:
        logging.warning("no calibration file - analysing raw sensor readings")
    rep = analyze(a.run, cfg, cal, with_systematics=not a.no_systematics, drift_method=a.drift)
    _print_report(rep)


def cmd_tumble(a):
    """Collect readings while the user slowly tumbles the probe, then fit hard/soft iron."""
    from .calibration import SensorCalibration, bootstrap_ellipsoid, fit_ellipsoid
    from .hardware.probe import SerialFieldProbe

    readings = []
    with SerialFieldProbe(a.port) as probe:
        print(f"Rotate the probe slowly through all orientations for {a.seconds:.0f} s (coils OFF)...")
        t_end = time.monotonic() + a.seconds
        while time.monotonic() < t_end:
            data, _ = probe.acquire(10)
            readings.append(data.mean(axis=0))
    readings = np.array(readings)
    hard, W, rms = fit_ellipsoid(readings, a.magnitude)
    cross, gains = bootstrap_ellipsoid(readings, a.magnitude)
    cal = SensorCalibration(hard_iron_ut=hard, soft_iron_inv=W, ellipsoid_rms_residual=rms,
                            cross_axis_sigma_mrad=cross, gain_sigma_rel=gains)
    cal.to_json(a.out)
    np.save(Path(a.out).with_suffix(".tumble.npy"), readings)
    print(f"{len(readings)} orientations, sphere rms residual {rms:.3f} uT, "
          f"cross-axis 1-sigma {np.round(cross, 2)} mrad -> {a.out}")


def cmd_noise(a):
    """Stationary noise / drift characterisation (Allan deviation)."""
    from .analysis import allan_deviation
    from .hardware.probe import SerialFieldProbe

    chunks = []
    with SerialFieldProbe(a.port) as probe:
        t_end = time.monotonic() + a.seconds
        while time.monotonic() < t_end:
            data, _ = probe.acquire(500)
            chunks.append(data)
    x = np.concatenate(chunks)
    np.save(a.out, x)
    for k, ax in enumerate("xyz"):
        tau, ad = allan_deviation(x[:, k], 100.0)
        i = int(np.argmin(ad))
        print(f"B{ax}: white noise {ad[0] * np.sqrt(tau[0]):.3f} uT/sqrt(Hz); "
              f"minimum ADEV {ad[i]:.3f} uT at tau = {tau[i]:.1f} s")


def _print_report(rep):
    import pandas as pd

    with pd.option_context("display.float_format", "{:.6g}".format, "display.width", 140):
        t = rep.fit.table()
        if rep.systematics is not None:
            t["systematic"] = rep.systematics.loc["total systematic"].to_numpy()
        print("\nFit parameters")
        print(t.to_string(index=False))
        f = rep.fit
        print(f"\nchi2/dof = {f.chi2_red:.3f}  (dof {f.dof}), condition number {f.condition_number:.3g}")
        print("\nExperiment vs simulation")
        print(rep.comparison.to_string(index=False))
    print("\nDerived quantities")
    print(json.dumps(rep.derived, indent=2, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(prog="qaxismap", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="run calibration + scan on the digital twin, then analyse")
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int)
    s.add_argument("--no-analysis", action="store_true")
    s.add_argument("--no-systematics", action="store_true")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("scan", help="run a scan on the real rig")
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--probe-port")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("analyze", help="analyse a scan directory")
    s.add_argument("run")
    s.add_argument("--config", required=True)
    s.add_argument("--calibration")
    s.add_argument("--drift", choices=["linear", "poly2"], default="linear")
    s.add_argument("--no-systematics", action="store_true")
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("tumble", help="hard/soft-iron calibration by tumbling the probe")
    s.add_argument("--port", required=True)
    s.add_argument("--seconds", type=float, default=120)
    s.add_argument("--magnitude", type=float, help="ambient |B| in uT from a reference magnetometer")
    s.add_argument("--out", default="calibration.json")
    s.set_defaults(func=cmd_tumble)

    s = sub.add_parser("noise", help="stationary Allan-deviation measurement")
    s.add_argument("--port", required=True)
    s.add_argument("--seconds", type=float, default=600)
    s.add_argument("--out", default="noise.npy")
    s.set_defaults(func=cmd_noise)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    a.func(a)


if __name__ == "__main__":
    main()
