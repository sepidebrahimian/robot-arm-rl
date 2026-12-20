"""Analytic joint-space reference trajectory."""

import json
from pathlib import Path

import numpy as np


class PeriodicReference:
    def __init__(self, a_deg, b_deg, period_s: float):
        a, b = np.deg2rad(a_deg), np.deg2rad(b_deg)
        if a.shape != (2,) or b.shape != (2,) or not np.isfinite([a, b]).all():
            raise ValueError("two finite endpoint angles required")
        if not np.isfinite(period_s) or period_s <= 0:
            raise ValueError("period must be positive and finite")
        self.period_s = period_s
        self._start = a
        self._delta = b - a
        self._omega = 2 * np.pi / period_s

    def at(self, t_s: float):
        """Return reference q, dq and ddq in radians and seconds."""
        phase = self._omega * t_s
        return (
            self._start + self._delta * (1 - np.cos(phase)) / 2,
            self._delta * self._omega * np.sin(phase) / 2,
            self._delta * self._omega**2 * np.cos(phase) / 2,
        )


def load_reference(config_path: str | Path) -> PeriodicReference:
    return PeriodicReference(**json.loads(Path(config_path).read_text())["reference"])
