import json

import numpy as np
import pytest

from qaxismap.analysis import Dataset, aggregate, allan_deviation, fit_joint
from qaxismap.model import ProbeModel
from qaxismap.pipeline import analyze
from qaxismap.simulate import run_simulated_campaign


def test_end_to_end_simulated_campaign_recovers_truth(tmp_path, rig_config):
    out, cal, rig = run_simulated_campaign(rig_config, tmp_path / "run", seed=11)
    rep = analyze(out, rig_config, cal, make_plots=True)
    fit = rep.fit
    assert fit.success
    assert 0.6 < fit.chi2_red < 1.5
    truth = rig_config.simulation["true_probe"]
    tot = dict(zip(fit.names, np.hypot(fit.stderr, rep.systematics.loc["total systematic"].to_numpy())))
    for name in ("x0_mm", "y0_mm", "z0_mm", "tilt_x", "tilt_y", "rot_a", "rot_b"):
        v, _ = fit.value(name)
        assert abs(v - truth[name]) < 4 * tot[name], name
    gain, _ = fit.value("helmholtz:gain")
    assert gain == pytest.approx(rig_config.simulation["true_currents"]["helmholtz"], abs=4 * tot["helmholtz:gain"])
    report = json.loads((out / "report.json").read_text())
    assert report["fit"]["strong_correlations"] == []
    assert (out / "field_profiles.png").exists() and (out / "error_budget.png").exists()
    # The design model (no free parameters) should be far worse than the fit.
    cmp = rep.comparison.set_index("dataset")
    assert (cmp["design_rms_uT"] > 20 * cmp["fit_rms_uT"]).all()


def test_single_helmholtz_scan_is_ill_conditioned(tmp_path, rig_config):
    """Documents why the rig measures the anti-Helmholtz configuration as well."""
    out, cal, _ = run_simulated_campaign(rig_config, tmp_path / "run", seed=12)
    from qaxismap.pipeline import build_datasets
    from qaxismap.scan import ScanResult, apply_calibration, correct_drift
    df, _ = correct_drift(apply_calibration(ScanResult.load(out).acquisitions, cal))
    agg = aggregate(df)
    both = build_datasets(rig_config, agg)
    h_only = fit_joint([both[0]])
    joint = fit_joint(both)
    i, j = h_only.names.index("z0_mm"), joint.names.index("z0_mm")
    assert joint.stderr[j] < h_only.stderr[i] / 2


def test_fit_with_offsets_single_state():
    from qaxismap.physics import coil_pair
    sys_ = coil_pair(0.03, 50, 1.0, separation=0.06)
    truth = ProbeModel(z0_mm=-10.0, x0_mm=0.5, off_x=20.0, off_y=-5.0, off_z=-40.0, gain=1.02)
    s = np.linspace(0, 25, 51)
    rng = np.random.default_rng(0)
    b = truth.predict(sys_, s) + rng.normal(0, 0.05, (51, 3))
    import pandas as pd
    data = pd.DataFrame({"s_mm": s, "s_err_mm": 0.0, "bx": b[:, 0], "by": b[:, 1], "bz": b[:, 2],
                         "ex": 0.05, "ey": 0.05, "ez": 0.05})
    fit = fit_joint([Dataset("scan", sys_, data, offsets=True)])
    assert fit.value("scan:off_z")[0] == pytest.approx(-40.0, abs=5 * fit.value("scan:off_z")[1])
    assert fit.value("z0_mm")[0] == pytest.approx(-10.0, abs=5 * fit.value("z0_mm")[1])


def test_allan_deviation_white_noise_slope():
    x = np.random.default_rng(0).normal(0, 1.0, 200_000)
    tau, ad = allan_deviation(x, 100.0)
    slope = np.polyfit(np.log(tau[:15]), np.log(ad[:15]), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.05)
    assert ad[0] == pytest.approx(1.0, rel=0.05)
