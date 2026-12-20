import csv
from dataclasses import replace
from math import degrees
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import load_nominal
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.evaluate import run_episode
from robot_arm_rl.metrics import (episode_metrics, failure_rate, keyed, paired_mean,
                                  shared_complete_keys, summarize_primary_pair, summarize_seeds)
from robot_arm_rl.scenarios import (Scenario, TrainingSampler, read_design, read_scenarios,
                                     reference_for, scenario_tables)

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/study.json"


def test_rebuild_scenarios_and_repeated_starts():
    design = read_design(CFG)
    regenerated = scenario_tables(design)
    assert all((CFG.parent / f).read_bytes() == contents for f, contents in regenerated.items())
    validation = read_scenarios(CFG.parent / "validation.csv")
    test = read_scenarios(CFG.parent / "test_cases.csv")
    with (CFG.parent / "test_starts.csv").open(newline="") as file:
        starts = {int(r["start_id"]): (float(r["offset1_deg"]), float(r["offset2_deg"]))
                  for r in csv.DictReader(file)}
    assert len(validation) == 12 and len(starts) == 10 and len(test) == 120
    assert {s.key for s in test} == {(c, p, k) for c in "ABCDEF" for p in ("primary", "transfer")
                                     for k in range(1, 11)}
    assert all(s.offsets_deg == starts[s.start_id] for s in test)
    assert validation[0].values == pytest.approx((1.1691254562770499, 1.1815982736371626,
                                                  0.058756997433675615, 0.064903919836657165, 0))
    assert starts[1] == pytest.approx((0.89322244994812827, 1.7465383294640007))


def test_table_duplicate_and_manifest_tamper_detected(tmp_path):
    cfg = tmp_path / CFG.name
    cfg.write_bytes(CFG.read_bytes())
    for name in ("validation.csv", "test_starts.csv", "test_cases.csv", "scenario_hashes.json"):
        (tmp_path / name).write_bytes((CFG.parent / name).read_bytes())
    file = tmp_path / "test_cases.csv"
    file.write_text(file.read_text() + file.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_scenarios(file)
    result = subprocess.run([sys.executable, str(ROOT / "scripts/build_cases.py"), "--config",
                             str(cfg), "--verify"], capture_output=True, text=True)
    assert result.returncode != 0 and "table differs" in result.stderr


def test_training_streams_and_transfer_reference():
    design, nominal = read_design(CFG), load_nominal(CFG)
    a = TrainingSampler(design, nominal, 22, randomized=False)
    b = TrainingSampler(design, nominal, 22, randomized=True)
    for _ in range(20):
        x, y = a.options(), b.options()
        np.testing.assert_array_equal(x["start_offset_deg"], y["start_offset_deg"])
        assert x["physical_params"] == nominal
        p = y["physical_params"]
        assert 0.8 <= p.m1 <= 1.2 and 0.8 <= p.m2 <= 1.2
        assert 0.035 <= p.b1 <= 0.065 and 0.035 <= p.b2 <= 0.065 and p.mp == 0
    ref = reference_for("transfer", CFG)
    np.testing.assert_allclose(np.rad2deg(ref.at(2)[0]), [-20, 35], atol=1e-10)
    np.testing.assert_allclose(np.rad2deg(ref.at(0)[0]), [-55, 70], atol=1e-10)


def test_metrics_on_small_known_values():
    errors = np.deg2rad(np.tile([[3, -3], [-3, 3]], (100, 1)))
    tau = np.tile([1.0, 2.0], (200, 1))
    kwargs = dict(terminated=False, truncated=True, expected_count=200, reason="time_limit",
                  limits_nm=[20, 8])
    m = episode_metrics(errors, tau, np.full(200, 0.02), **kwargs)
    assert m.rmse_deg == pytest.approx((3, 3))
    assert m.effort_nm2_s == pytest.approx(20)
    tau[6] = [20, 8]
    m = episode_metrics(errors, tau, np.full(200, 0.02), **kwargs)
    assert m.near_limit_pct == pytest.approx(0.5)
    fail = episode_metrics(errors[:1], tau[:1], [0.002],
                           **{**kwargs, "terminated": True, "truncated": False, "reason": "angle_limit"})
    assert not fail.complete and fail.effort_nm2_s is None
    assert fail.duration_s == pytest.approx(0.002)
    with pytest.raises(ValueError, match="incomplete"):
        episode_metrics(errors[:1], tau[:1], [0.02], **kwargs)
    with pytest.raises(ValueError, match="unambiguous"):
        episode_metrics(errors, tau, np.full(200, 0.02), **{**kwargs, "truncated": False})
    assert failure_rate([fail]*2 + [m]*8) == pytest.approx(20)
    assert failure_rate([fail]) == 100
    with pytest.raises(ValueError, match="duplicate"):
        keyed([("a", m), ("a", fail)])
    pair = paired_mean({"a": m, "b": fail}, {"a": fail, "b": m})
    assert pair["shared"] == 0 and pair["difference_right_minus_left_deg"] is None
    assert shared_complete_keys({"a": m}, {"a": fail}, {"a": m}) == set()
    with pytest.raises(ValueError, match="same planned keys"):
        paired_mean({"a": m}, {"b": m})


def test_equal_case_weight_and_missing_common_case():
    m = episode_metrics([[0, 0]], [[0, 0]], [4.0], terminated=False, truncated=True,
                        expected_count=1, reason="time_limit", limits_nm=[20, 8])
    keys = [("B", "primary", 1), ("B", "primary", 2), ("C", "primary", 1), ("D", "primary", 1)]
    left = {k: replace(m, joint_score_deg=1) for k in keys}
    right = {k: replace(m, joint_score_deg=s) for k, s in zip(keys, [1, 1, 4, 7], strict=True)}
    assert summarize_primary_pair(left, right)["paired_difference_deg"] == pytest.approx(3)
    right[keys[-1]] = replace(m, complete=False, joint_score_deg=None)
    summary = summarize_primary_pair(left, right)
    assert summary["paired_difference_deg"] is None
    assert summary["failure_difference_pp"] == pytest.approx(100 / 3)
    assert summarize_seeds({11: 1, 22: 2, 33: 3})["sample_sd"] == 1


def test_evaluator_on_separate_toy_case():
    env = DirectTorqueEnv(CFG)
    ctl = load_controller(CFG, env.nominal)
    toy = Scenario("toy", "primary", 1, (1.0, 1.0, 0.05, 0.05, 0), (0, 0))
    seen = []

    def action(_obs, env):
        return ctl.command(env.state, env.reference.at(env.time_s))[1] / env.limits_nm

    m = run_episode(env, CFG, toy, action, on_step=lambda *row: seen.append(row))
    assert m.complete and len(seen) == 200 and m.duration_s == pytest.approx(4)
    independent = degrees(np.sqrt(sum(x[-1]["q_error_rad"][1]**2 for x in seen) / len(seen)))
    assert m.rmse_deg[1] == pytest.approx(independent)
    assert seen[-1][-1]["case_id"] == "toy" and seen[-1][4] is True
