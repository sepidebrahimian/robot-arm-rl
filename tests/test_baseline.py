from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from robot_arm_rl.baseline import simulate_baseline
from robot_arm_rl.config import Timing, load_timing
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import load_nominal
from robot_arm_rl.reference import load_reference

CFG = Path(__file__).resolve().parents[1] / "configs/study.json"
P = load_nominal(CFG)
REF = load_reference(CFG)
CONTROLLER = load_controller(CFG, P)
CLOCK = load_timing(CFG)


def test_reference_endpoints_and_derivatives():
    expected = [[-55, 70], [-35, 55], [-15, 40], [-35, 55], [-55, 70]]
    np.testing.assert_allclose([np.rad2deg(REF.at(t)[0]) for t in range(5)], expected,
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(REF.at(1)[1], -REF.at(3)[1], atol=1e-13)
    for t in (0.33, 2.45):
        h = 1e-5
        a, b = REF.at(t - h), REF.at(t + h)
        np.testing.assert_allclose((b[0] - a[0]) / (2 * h), REF.at(t)[1], atol=1e-8)
        np.testing.assert_allclose((b[1] - a[1]) / (2 * h), REF.at(t)[2], atol=1e-8)


def test_example_torque_and_saturation():
    z = np.r_[np.deg2rad([-40, 59]), [0.4, -0.23]]
    raw, applied = CONTROLLER.command(z, REF.at(1))
    np.testing.assert_allclose(raw, [11.24131, 2.88605], rtol=0, atol=1e-4)
    np.testing.assert_array_equal(raw, applied)
    _, clipped = CONTROLLER.command(np.array([-12, -12, 0, 0]), REF.at(0))
    assert np.all(np.abs(clipped) <= CONTROLLER.limits_nm)
    assert np.any(np.abs(clipped) == CONTROLLER.limits_nm)


@pytest.mark.parametrize(("m2", "rmse", "effort"), [
    (1.0, [0.04324942, 0.09551529], 288.724015),
    (1.2, [1.21564060, 2.62579460], 384.590905),
])
def test_baseline_against_independent_reference(m2, rmse, effort, monkeypatch):
    from robot_arm_rl import baseline
    step_original = baseline.rk4_step
    held = []

    def spy(z, tau, p, dt):
        held.append(np.array(tau))
        return step_original(z, tau, p, dt)

    monkeypatch.setattr(baseline, "rk4_step", spy)
    run = simulate_baseline(REF, CONTROLLER, replace(P, m2=m2), CLOCK)
    result = run.summary()
    assert result["states"] == 201 and result["decisions"] == 200
    assert len(held) == 2000
    np.testing.assert_array_equal(np.asarray(held), np.repeat(run.applied_torque, 10, axis=0))
    np.testing.assert_allclose(result["rmse_deg"], rmse, rtol=0, atol=0.002)
    assert result["effort_nm2_s"] == pytest.approx(effort, abs=0.05)
    assert run.time_s[-1] == 4.0
    initial, _ = CONTROLLER.command(run.states[0], REF.at(0))
    np.testing.assert_array_equal(initial, run.raw_torque[0])


@pytest.mark.parametrize(("ms", "nominal", "heavy"), [
    (40, 0.18143, 2.65043),
    (20, 0.09552, 2.62579),
    (10, 0.04896, 2.61531),
    (5, 0.02478, 2.61061),
])
def test_sampling_period_sweep(ms, nominal, heavy):
    clock = Timing(Decimal("0.001"), Decimal(ms) / 1000, Decimal("4"))
    for m2, expected in ((1.0, nominal), (1.2, heavy)):
        results = simulate_baseline(REF, CONTROLLER, replace(P, m2=m2), clock).summary()
        assert results["rmse_deg"][1] == pytest.approx(expected, abs=0.002)
