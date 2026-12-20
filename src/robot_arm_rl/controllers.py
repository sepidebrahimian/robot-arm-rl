"""Nominal computed-torque controller with symmetric actuator limits."""

import json
from pathlib import Path

import numpy as np

from robot_arm_rl.dynamics import PhysicalParams, model_terms


class ComputedTorque:
    def __init__(self, nominal: PhysicalParams, kp: float, kd: float, limits_nm):
        limits = np.array(limits_nm, dtype=np.float64)
        if limits.shape != (2,) or not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("two finite positive torque magnitudes required")
        self.nominal, self.kp, self.kd, self.limits_nm = nominal, kp, kd, limits

    def command(self, z, target):
        """Return raw and applied commands from measured state and current target."""
        qr, dqr, ddqr = target
        q, dq = z[:2], z[2:]
        inertia, coupling, gravity, friction = model_terms(q, dq, self.nominal)
        wanted_accel = ddqr + self.kp * (qr - q) + self.kd * (dqr - dq)
        raw = inertia @ wanted_accel + coupling + gravity + friction
        return raw, np.clip(raw, -self.limits_nm, self.limits_nm)


def load_controller(config_path: str | Path, nominal: PhysicalParams) -> ComputedTorque:
    params = json.loads(Path(config_path).read_text())["controller"]
    return ComputedTorque(nominal, **params)
