"""Roll out a fixed scenario without altering a policy or randomizing its start."""

from robot_arm_rl.metrics import episode_metrics
from robot_arm_rl.scenarios import reference_for


def run_episode(env, config_path, scenario, action_for, *, on_step=None):
    """The callable gets (observation, env); DDPG call sites get only observation."""
    opts = {"reference": reference_for(scenario.path_id, config_path),
            "physical_params": scenario.plant(env.nominal), "start_offset_deg": scenario.offsets_deg,
            "case_id": scenario.case_id}
    obs, _ = env.reset(options=opts)
    errors, torques, elapsed = [], [], []
    expected = env.timing.decisions_per_episode
    for _ in range(expected):
        before = obs
        obs, reward, terminated, truncated, info = env.step(action_for(before, env))
        errors.append(info["q_error_rad"])
        torques.append(info["torque_nm"])
        elapsed.append(info["time_s"] - info["time_before_s"])
        if on_step is not None:
            on_step(before, obs, reward, terminated, truncated, info)
        if terminated or truncated:
            return episode_metrics(errors, torques, elapsed, terminated=terminated, truncated=truncated,
                                   expected_count=expected, reason=info["end_reason"],
                                   limits_nm=env.limits_nm)
    raise RuntimeError("episode reached the decision count without an end flag")


if __name__ == "__main__":
    from robot_arm_rl.final_eval import main
    main()
