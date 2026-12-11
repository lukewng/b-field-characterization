import numpy as np
import pytest

from coldions.hardware.sim import SimulatedClock, SimulatedStage
from coldions.scan import ScanPlan, ScanResult


def test_positions_include_endpoint_without_float_drift():
    p = ScanPlan(start_mm=0, stop_mm=1.0, step_mm=0.1).positions()
    assert len(p) == 11 and p[-1] == 1.0


@pytest.mark.parametrize("step", [0.0, -0.5])
def test_non_positive_step_rejected(step):
    # The original notebook looped forever for a step of 0.
    with pytest.raises(ValueError):
        ScanPlan(step_mm=step).positions()


@pytest.mark.parametrize("order", ["sequential", "random", "interleaved"])
def test_sequence_covers_every_point_each_pass(order):
    plan = ScanPlan(step_mm=1.0, passes=3, order=order, reference_every=7)
    seq = plan.sequence()
    pts = [x for k, x, _ in seq if k == "point"]
    assert sorted(pts) == sorted(list(plan.positions()) * 3)
    refs = [i for i, (k, _, _) in enumerate(seq) if k == "reference"]
    assert refs[0] == 0 and refs[-1] == len(seq) - 1
    assert max(np.diff(refs)) <= plan.reference_every + 1


def test_stage_single_sided_approach_removes_backlash():
    st = SimulatedStage(SimulatedClock(), backlash_mm=0.01, scale_error=0.0, encoder_noise_mm=0.0)
    st.move_to(10.0)
    st.move_to(5.0)  # approached from above: overshoots below, then comes up
    assert st.true_mm == pytest.approx(5.0)
    st_naive = SimulatedStage(SimulatedClock(), backlash_mm=0.01, approach_backlash_mm=0.0, scale_error=0.0,
                              encoder_noise_mm=0.0)
    st_naive.move_to(10.0)
    st_naive.move_to(5.0)
    assert st_naive.true_mm == pytest.approx(5.01)
    with pytest.raises(ValueError):
        st.move_to(26.0)


def test_simulated_scan_save_load_roundtrip(tmp_path, rig_config):
    from coldions.scan import Scanner
    from coldions.simulate import build_rig

    rig = build_rig(rig_config, seed=0)
    plan = ScanPlan(step_mm=5.0, n_samples=10, passes=1, states=("H+", "H-"), reference_every=3)
    res = Scanner(rig.stage, rig.probe, plan, driver=rig.driver, now=rig.now, sleep=rig.clock.advance).run()
    assert set(res.acquisitions["state"]) == {"H+", "H-"}
    assert len(res.samples) == len(res.acquisitions)
    res.save(tmp_path / "run")
    back = ScanResult.load(tmp_path / "run")
    assert back.plan.states == ("H+", "H-")
    np.testing.assert_allclose(back.samples[3], res.samples[3])


def test_states_require_driver(rig_config):
    from coldions.scan import Scanner
    with pytest.raises(ValueError):
        Scanner(None, None, ScanPlan(states=("H+",)))
