from dataclasses import replace
from pathlib import Path

from gymnasium.utils.env_checker import check_env as gym_check
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env as sb3_check
from stable_baselines3.common.vec_env import DummyVecEnv

from robot_arm_rl.controllers import load_controller
from robot_arm_rl.env import DirectTorqueEnv, reward_terms

CFG = Path(__file__).resolve().parents[1] / "configs/study.json"
MANUAL = np.r_[np.deg2rad([-40, 59]), [0.4, -0.23]]


def test_env_checkers():
    with pytest.warns(UserWarning, match="infinity"):
        gym_check(DirectTorqueEnv(CFG), skip_render_check=True)
    sb3_check(DirectTorqueEnv(CFG))


def test_manual_step_against_independent_reference():
    env = DirectTorqueEnv(CFG)
    obs, _ = env.reset(seed=11, options={"state": MANUAL, "decision_count": 50})
    assert obs.dtype == np.float32
    assert env.state.dtype == np.float64
    np.testing.assert_allclose(obs, [-0.2222222, 0.3277778, 0.05, -0.02875, 0.0277778,
                                     -0.0222222, 0.0148311, -0.0181234, 0, 0], atol=1e-5)
    _, reward, fail, time, info = env.step([0.4, 0.3])
    assert (fail, time) == (False, False)
    assert info["substeps"] == 10 and info["time_s"] == pytest.approx(1.02)
    np.testing.assert_allclose(info["torque_nm"], [8, 2.4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.rad2deg(env.state[:2]), [-39.54709277, 58.75659298], atol=0.001)
    np.testing.assert_allclose(np.rad2deg(info["q_error_rad"]), [5.17530795, -4.22775437], atol=0.001)
    np.testing.assert_allclose(info["dq_error_rad_s"], [0.15799497, -0.21705201], atol=1e-5)
    assert reward == pytest.approx(0.942636901, abs=1e-5)


def test_reward_zero_error_and_direct_zero_torque():
    assert reward_terms([0, 0], [0, 0], [0, 0])[0] == 1
    env = DirectTorqueEnv(CFG)
    env.reset(options={"state": [0, 0, 0, 0]})
    _, _, _, _, info = env.step([0, 0])
    np.testing.assert_array_equal(info["torque_nm"], [0, 0])
    assert np.linalg.norm(info["state_after"]) > 0


def test_clip_and_reject_invalid_actions():
    env = DirectTorqueEnv(CFG)
    env.reset(seed=1)
    for action in ([0], [np.nan, 0], [np.inf, 0]):
        with pytest.raises(ValueError, match="two finite"):
            env.step(action)
    _, _, _, _, info = env.step([2.5, -4])
    np.testing.assert_array_equal(info["action_applied"], [1, -1])
    np.testing.assert_array_equal(info["torque_nm"], [20, -8])


def test_reproducibility_and_hidden_mass():
    plant_a, plant_b = DirectTorqueEnv(CFG), DirectTorqueEnv(CFG)
    opts = {"state": MANUAL, "decision_count": 50}
    a, _ = plant_a.reset(seed=5, options=opts)
    b, _ = plant_b.reset(seed=5, options={**opts, "physical_params": replace(plant_a.nominal, m2=1.2)})
    np.testing.assert_array_equal(a, b)
    after_a, *_ = plant_a.step([0.4, 0.3])
    after_b, *_ = plant_b.step([0.4, 0.3])
    assert not np.allclose(after_a, after_b)
    a, _ = plant_a.reset(seed=991)
    b, _ = plant_b.reset(seed=991)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("decision", [0, 199])
def test_failure_at_first_substep_and_precedence(decision):
    env = DirectTorqueEnv(CFG)
    env.reset(options={"state": [np.pi - 0.001, 0, 1, 0], "decision_count": decision})
    obs, _, fail, time, info = env.step([0, 0])
    assert (fail, time) == (True, False)
    assert info["end_reason"] == "angle_limit"
    assert info["substeps"] == 1
    assert info["time_s"] == pytest.approx(decision * 0.02 + 0.002)
    np.testing.assert_array_equal(info["terminal_observation"], obs)
    with pytest.raises(RuntimeError, match="reset is required"):
        env.step([0, 0])


def test_strict_limits_and_numeric_error(monkeypatch):
    import robot_arm_rl.env as module
    env = DirectTorqueEnv(CFG)
    env.reset(seed=2)
    monkeypatch.setattr(module, "rk4_step", lambda *a: np.array([np.pi, 0, 8, 0]))
    assert env.step([0, 0])[2:4] == (False, False)
    monkeypatch.setattr(module, "rk4_step", lambda *a: np.array([0, 0, 8.01, 0]))
    assert env.step([0, 0])[-1]["end_reason"] == "speed_limit"
    env.reset(seed=2)
    monkeypatch.setattr(module, "rk4_step", lambda *a: np.array([0, np.nan, 0, 0]))
    with pytest.raises(FloatingPointError):
        env.step([0, 0])
    with pytest.raises(RuntimeError):
        env.step([0, 0])


def test_vec_env_time_limit_preserves_terminal_observation():
    env = DirectTorqueEnv(CFG)
    vec = DummyVecEnv([lambda: env])
    vec.set_options({"decision_count": 199, "start_offset_deg": [0, 0]})
    before = vec.reset()
    obs, _, dones, infos = vec.step(np.array([[0, 0]], dtype=np.float32))
    assert dones[0] and infos[0]["TimeLimit.truncated"]
    assert infos[0]["decision_count"] == 200 and infos[0]["time_s"] == pytest.approx(4.0)
    assert infos[0]["end_reason"] == "time_limit"
    final = infos[0]["terminal_observation"]
    assert final.shape == before[0].shape
    assert not np.allclose(final, obs[0])


def test_bootstrap_or_failure_penalty():
    from stable_baselines3.common.buffers import ReplayBuffer

    env = DirectTorqueEnv(CFG)
    buffer = ReplayBuffer(3, env.observation_space, env.action_space, device="cpu")
    batch_obs = np.zeros((1, 10), dtype=np.float32)
    batch_act = np.zeros((1, 2), dtype=np.float32)
    for terminated, truncated in [(False, False), (False, True), (True, False)]:
        buffer.add(batch_obs, batch_obs, batch_act, np.array([0.8 - 10 * terminated]),
                   np.array([terminated or truncated]), [{"TimeLimit.truncated": truncated}])
    data = buffer._get_samples(np.array([0, 1, 2]))
    np.testing.assert_array_equal(data.dones.cpu().numpy().ravel(), [0, 0, 1])
    target = data.rewards + (1 - data.dones) * 0.99 * 4
    np.testing.assert_allclose(target.cpu().numpy().ravel(), [4.76, 4.76, -9.2], atol=1e-6)


@pytest.mark.parametrize(("m2", "ref_error", "ref_effort"), [
    (1.0, [0.04324942, 0.09551529], 288.724015),
    (1.2, [1.21564060, 2.62579460], 384.590905),
])
def test_classical_baseline_using_gymnasium(m2, ref_error, ref_effort):
    env = DirectTorqueEnv(CFG)
    ctl = load_controller(CFG, env.nominal)
    env.reset(seed=9, options={"start_offset_deg": [0, 0],
                               "physical_params": replace(env.nominal, m2=m2)})
    errors, effort = [], 0.0
    for _ in range(200):
        _, torque = ctl.command(env.state, env.reference.at(env.time_s))
        _, _, terminated, truncated, info = env.step(torque / env.limits_nm)
        assert not terminated
        errors.append(np.rad2deg(info["q_error_rad"]))
        effort += (info["time_s"] - info["time_before_s"]) * np.sum(info["torque_nm"]**2)
    assert truncated and info["physics_count"] == 2000
    np.testing.assert_allclose(np.sqrt(np.mean(np.array(errors)**2, axis=0)), ref_error,
                               atol=0.002, rtol=0)
    assert effort == pytest.approx(ref_effort, abs=0.05)
