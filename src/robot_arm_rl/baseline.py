"""Run a nominal computed-torque controller on the supplied physical plant."""

from dataclasses import dataclass

import numpy as np

from robot_arm_rl.config import Timing
from robot_arm_rl.controllers import ComputedTorque
from robot_arm_rl.dynamics import PhysicalParams, rk4_step
from robot_arm_rl.reference import PeriodicReference


@dataclass
class BaselineRun:
    time_s: np.ndarray
    states: np.ndarray
    target_q: np.ndarray
    raw_torque: np.ndarray
    applied_torque: np.ndarray

    @property
    def errors_deg(self):
        return np.rad2deg(self.target_q[1:] - self.states[1:, :2])

    def summary(self):
        elapsed = np.diff(self.time_s)
        return {
            "states": len(self.states),
            "decisions": len(self.applied_torque),
            "rmse_deg": np.sqrt(np.mean(self.errors_deg**2, axis=0)).tolist(),
            "effort_nm2_s": float(elapsed @ np.sum(self.applied_torque**2, axis=1)),
        }


def simulate_baseline(
    reference: PeriodicReference,
    controller: ComputedTorque,
    plant: PhysicalParams,
    timing: Timing,
) -> BaselineRun:
    """Issue a torque at each decision start, then record its actual end state."""
    count = timing.decisions_per_episode
    n_sub = timing.physics_steps_per_decision
    physics_dt = float(timing.physics_step_s)
    period = float(timing.decision_period_s)
    time = period * np.arange(count + 1, dtype=np.float64)
    states = np.empty((count + 1, 4))
    targets = np.empty((count + 1, 2))
    raw = np.empty((count, 2))
    applied = np.empty((count, 2))
    states[0] = np.r_[reference.at(0)[0], [0.0, 0.0]]
    for k in range(count):
        ref = reference.at(time[k])
        targets[k] = ref[0]
        raw[k], applied[k] = controller.command(states[k], ref)
        z = states[k]
        for _ in range(n_sub):
            z = rk4_step(z, applied[k], plant, physics_dt)
        states[k + 1] = z
    targets[-1] = reference.at(time[-1])[0]
    if not all(np.isfinite(a).all() for a in (states, targets, raw, applied)):
        raise RuntimeError("baseline produced nonfinite values")
    return BaselineRun(time, states, targets, raw, applied)
