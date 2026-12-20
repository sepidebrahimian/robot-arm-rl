"""Gymnasium environment with direct normalized joint torque actions."""

from dataclasses import asdict
import json
from math import exp, pi
from pathlib import Path

import gymnasium as gym
import numpy as np

from robot_arm_rl.config import load_timing
from robot_arm_rl.dynamics import PhysicalParams, load_nominal, rk4_step
from robot_arm_rl.reference import load_reference

ANGLE_LIMIT_RAD = pi
SPEED_LIMIT_RAD_S = 8.0


def reward_terms(q_error, dq_error, bounded_action, *, terminated=False):
    """Return one reward and its dimensionless components."""
    e = float(np.mean((np.asarray(q_error) / 0.35)**2))
    v = float(np.mean((np.asarray(dq_error) / 2.0)**2))
    u = float(np.mean(np.asarray(bounded_action)**2))
    return exp(-e - 0.1 * v) - 0.02 * u - 10.0 * terminated, {"E": e, "V": v, "U": u}


class DirectTorqueEnv(gym.Env):
    """Two-link 2R arm with hidden physical parameters and a time limit."""

    metadata = {"render_modes": []}

    def __init__(self, config_path: str | Path):
        self.timing = load_timing(config_path)
        self.nominal = load_nominal(config_path)
        self.default_reference = load_reference(config_path)
        self.limits_nm = np.asarray(json.loads(Path(config_path).read_text())
                                    ["controller"]["limits_nm"], dtype=np.float64)
        self._dt = float(self.timing.physics_step_s)
        self._substeps = self.timing.physics_steps_per_decision
        self._max_decisions = self.timing.decisions_per_episode
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(10,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self._needs_reset = True

    @property
    def state(self):
        return self._z.copy()

    @property
    def time_s(self):
        return self._physics_count * self._dt

    def _obs(self, target):
        qr, dqr, ddqr = target
        q, dq = self._z[:2], self._z[2:]
        values = np.concatenate((q / pi, dq / 8, (qr - q) / pi, (dqr - dq) / 10, ddqr / 2))
        values = values.astype(np.float32)
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite observation; episode invalid")
        return values

    def _episode_info(self):
        return {
            "time_s": self.time_s,
            "decision_count": self._decision_count,
            "physics_count": self._physics_count,
            "physical_params": self._physical_info.copy(),
            "seed": self.np_random_seed,
            "case_id": self._case_id,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = dict(options or {})
        unexpected = options.keys() - {"reference", "physical_params", "state", "decision_count",
                                       "case_id", "start_offset_deg"}
        if unexpected:
            raise ValueError(f"unknown reset options: {sorted(unexpected)}")
        self._needs_reset = True
        self.reference = options.get("reference", self.default_reference)
        self.plant = options.get("physical_params", self.nominal)
        if not isinstance(self.plant, PhysicalParams):
            raise TypeError("physical_params must be a PhysicalParams instance")
        self._physical_info = asdict(self.plant)
        self._case_id = options.get("case_id")
        decisions = options.get("decision_count", 0)
        if type(decisions) is not int or not 0 <= decisions < self._max_decisions:
            raise ValueError("reset decision_count out of range")
        self._decision_count = decisions
        self._physics_count = decisions * self._substeps
        target = self.reference.at(self.time_s)
        state = options.get("state")
        if state is None:
            offset = options.get("start_offset_deg")
            if offset is None:
                offset = self.np_random.uniform(-2.0, 2.0, size=2) if decisions == 0 else [0, 0]
            offset = np.asarray(offset, dtype=np.float64)
            if offset.shape != (2,) or not np.isfinite(offset).all():
                raise ValueError("start_offset_deg must be two finite offsets")
            state = np.r_[target[0] + np.deg2rad(offset), [0.0, 0.0]]
        self._z = np.array(state, dtype=np.float64, copy=True)
        if self._z.shape != (4,) or not np.isfinite(self._z).all():
            raise ValueError("reset state must contain four finite values")
        obs = self._obs(target)
        self._needs_reset = False
        return obs, self._episode_info()

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("reset is required before step")
        requested = np.asarray(action, dtype=np.float64)
        if requested.shape != (2,) or not np.isfinite(requested).all():
            raise ValueError("action must contain two finite values")
        bounded = np.clip(requested, -1.0, 1.0)
        tau = bounded * self.limits_nm
        time_before, z_before = self.time_s, self._z.copy()
        q_ref_before = self.reference.at(time_before)
        reason = None
        self._needs_reset = True  # If integration fails, the partial transition is never reused.
        for n in range(1, self._substeps + 1):
            self._z = rk4_step(self._z, tau, self.plant, self._dt)
            self._physics_count += 1
            if not np.isfinite(self._z).all():
                raise FloatingPointError("nonfinite physical state; episode invalid")
            if np.any(np.abs(self._z[:2]) > ANGLE_LIMIT_RAD):
                reason = "angle_limit"
            elif np.any(np.abs(self._z[2:]) > SPEED_LIMIT_RAD_S):
                reason = "speed_limit"
            if reason:
                break
        self._decision_count += 1
        terminated = reason is not None
        truncated = self._decision_count >= self._max_decisions and not terminated
        qr, dqr, ddqr = self.reference.at(self.time_s)
        obs = self._obs((qr, dqr, ddqr))
        qe, dqe = qr - self._z[:2], dqr - self._z[2:]
        reward, terms = reward_terms(qe, dqe, bounded, terminated=terminated)
        info = self._episode_info()
        info.update({
            "time_before_s": time_before, "substeps": n, "state_before": z_before,
            "state_after": self._z.copy(), "reference_before": q_ref_before,
            "reference_after": (qr.copy(), dqr.copy(), ddqr.copy()),
            "action_before_clip": requested.copy(), "action_applied": bounded,
            "torque_nm": tau, "q_error_rad": qe, "dq_error_rad_s": dqe,
            "reward_terms": terms, "end_reason": reason or ("time_limit" if truncated else None),
        })
        if terminated or truncated:
            info["terminal_observation"] = obs.copy()
        self._needs_reset = terminated or truncated
        return obs, reward, terminated, truncated, info
