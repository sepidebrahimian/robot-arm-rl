"""Run the specified manual transition and real end-to-end baseline in Gymnasium."""

import argparse
from dataclasses import replace
import json
import re
from pathlib import Path
import warnings

from gymnasium.utils.env_checker import check_env as gym_check
import numpy as np
from stable_baselines3.common.env_checker import check_env as sb3_check

from robot_arm_rl.controllers import load_controller
from robot_arm_rl.env import DirectTorqueEnv


def classical_episode(config, m2):
    env = DirectTorqueEnv(config)
    controller = load_controller(config, env.nominal)
    env.reset(seed=9, options={"start_offset_deg": [0, 0],
                               "physical_params": replace(env.nominal, m2=m2)})
    errors_deg, effort = [], 0.0
    for _ in range(env.timing.decisions_per_episode):
        _, torque = controller.command(env.state, env.reference.at(env.time_s))
        _, _, terminated, truncated, info = env.step(torque / env.limits_nm)
        if terminated:
            raise RuntimeError(f"baseline failed early: {info['end_reason']}")
        errors_deg.append(np.rad2deg(info["q_error_rad"]))
        effort += (info["time_s"] - info["time_before_s"]) * np.sum(info["torque_nm"]**2)
    if not truncated:
        raise RuntimeError("baseline never marked the scheduled time limit")
    return {"m2_kg": m2, "rmse_deg": np.sqrt(np.mean(np.square(errors_deg), axis=0)).tolist(),
            "effort_nm2_s": float(effort), "time_s": info["time_s"],
            "end_reason": info["end_reason"], "decisions": info["decision_count"],
            "physics_steps": info["physics_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gym_check(DirectTorqueEnv(args.config), skip_render_check=True)
        sb3_check(DirectTorqueEnv(args.config))
    env = DirectTorqueEnv(args.config)
    z = np.r_[np.deg2rad([-40, 59]), [0.4, -0.23]]
    before, _ = env.reset(seed=11, options={"state": z, "decision_count": 50})
    after, reward, term, trunc, info = env.step([0.4, 0.3])
    ends = {}
    for step in (0, 199):
        env.reset(options={"state": [np.pi - 0.001, 0, 1, 0], "decision_count": step})
        _, r, term_f, trunc_f, check = env.step([0, 0])
        ends[f"failure_on_decision_{step+1}"] = {
            "terminated": term_f, "truncated": trunc_f, "time_s": check["time_s"],
            "end_reason": check["end_reason"], "substeps": check["substeps"], "reward": r,
        }
    report = {
        "checkers": ["Gymnasium", "Stable-Baselines3"], "warnings": [re.sub(r"\x1b\[[0-9;]*m", "", str(w.message)) for w in caught],
        "manual": {"obs_before": before.tolist(), "obs_after": after.tolist(),
                   "t_before_s": info["time_before_s"], "t_after_s": info["time_s"],
                   "substeps": info["substeps"], "next_angles_deg": np.rad2deg(info["state_after"][:2]).tolist(),
                   "error_deg": np.rad2deg(info["q_error_rad"]).tolist(),
                   "velocity_error_rad_s": info["dq_error_rad_s"].tolist(), "reward": reward,
                   "reward_terms": info["reward_terms"], "torque_nm": info["torque_nm"].tolist(),
                   "terminated": term, "truncated": trunc},
        "ends": ends,
        "baseline_replays": [classical_episode(args.config, m2) for m2 in (1.0, 1.2)],
    }
    out = Path("reports/tables/s04_env_checks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
