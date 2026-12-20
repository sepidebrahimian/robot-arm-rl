"""Load and validate study settings without floating-point timing drift."""

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path

METHOD_IDS = ("ct", "ddpg_nominal", "ddpg_randomized")


def _exact_steps(period: Decimal, step: Decimal, label: str) -> int:
    if not period.is_finite() or not step.is_finite() or period <= 0 or step <= 0:
        raise ValueError(f"{label} requires finite positive durations")
    p, q = period.as_integer_ratio()
    r, s = step.as_integer_ratio()
    quotient, remainder = divmod(p * s, q * r)
    if remainder:
        raise ValueError(f"{label} must be an integer multiple")
    return quotient


@dataclass(frozen=True)
class Timing:
    physics_step_s: Decimal
    decision_period_s: Decimal
    episode_duration_s: Decimal

    @property
    def physics_steps_per_decision(self) -> int:
        return _exact_steps(self.decision_period_s, self.physics_step_s, "decision period")

    @property
    def decisions_per_episode(self) -> int:
        return _exact_steps(self.episode_duration_s, self.decision_period_s, "episode duration")


def load_timing(config_path: str | Path) -> Timing:
    """Load the study clock; reject unsupported schemas or invalid time grids."""
    path = Path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if config.get("schema_version") != 1 or tuple(config.get("method_ids", ())) != METHOD_IDS:
        raise ValueError("unsupported schema or study method IDs")
    raw = config["timing"]
    keys = ("physics_step_s", "decision_period_s", "episode_duration_s")
    if any(type(raw[key]) not in (int, Decimal) for key in keys):
        raise ValueError("study durations must be JSON numbers")
    timing = Timing(*(Decimal(raw[key]) for key in keys))
    _ = timing.physics_steps_per_decision, timing.decisions_per_episode
    return timing
