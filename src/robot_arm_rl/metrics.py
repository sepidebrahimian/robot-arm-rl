"""Tracking metrics and matched comparisons that retain failures."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpisodeMetrics:
    complete: bool
    n: int
    duration_s: float
    reason: str
    rmse_deg: tuple[float, float] | None = None
    peak_deg: tuple[float, float] | None = None
    joint_score_deg: float | None = None
    effort_nm2_s: float | None = None
    near_limit_pct: float | None = None


def episode_metrics(errors_rad, torques_nm, elapsed_s, *, terminated, truncated, expected_count,
                    reason, limits_nm):
    e, tau, dt = map(lambda x: np.asarray(x, dtype=np.float64),
                     (errors_rad, torques_nm, elapsed_s))
    n = len(dt)
    limits = np.array(limits_nm)
    if n < 1 or n > expected_count or e.shape != (n, 2) or tau.shape != (n, 2) or dt.shape != (n,):
        raise ValueError("incomplete or inconsistent episode arrays")
    if not all(np.isfinite(v).all() for v in (e, tau, dt, limits)) or np.any(dt <= 0):
        raise ValueError("invalid numerical episode data")
    if limits.shape != (2,) or np.any(limits <= 0) or np.any(np.abs(tau) > limits + 1e-10):
        raise ValueError("invalid torque limits or commands")
    if terminated == truncated or not reason:
        raise ValueError("episode has no unambiguous end reason")
    duration = float(dt.sum())
    if terminated:
        return EpisodeMetrics(False, n, duration, reason)
    if n != expected_count or reason != "time_limit":
        raise ValueError("incomplete time-limited episode")
    deg = np.rad2deg(e)
    rmse = np.sqrt(np.mean(deg**2, axis=0))
    return EpisodeMetrics(
        True, n, duration, reason,
        tuple(rmse.tolist()), tuple(np.max(np.abs(deg), axis=0).tolist()),
        float(rmse.mean()), float(dt @ np.sum(tau**2, axis=1)),
        100.0 * float(np.mean(np.max(np.abs(tau) / limits, axis=1) >= 0.99)),
    )


def keyed(rows):
    out = {}
    for key, metrics in rows:
        if key in out:
            raise ValueError(f"duplicate episode key: {key}")
        out[key] = metrics
    return out


def failure_rate(rows):
    rows = tuple(rows)
    if not rows:
        return None
    return 100 * sum(not r.complete for r in rows) / len(rows)


def paired_mean(left: dict, right: dict):
    if left.keys() != right.keys():
        raise ValueError("paired runs must have the same planned keys")
    matched = [k for k in left if left[k].complete and right[k].complete]
    a = float(np.mean([left[k].joint_score_deg for k in matched])) if matched else None
    b = float(np.mean([right[k].joint_score_deg for k in matched])) if matched else None
    return {"attempted": len(left), "shared": len(matched), "left_score_deg": a,
            "right_score_deg": b, "difference_right_minus_left_deg": b - a if matched else None}


def shared_complete_keys(*groups):
    if not groups:
        return set()
    if any(group.keys() != groups[0].keys() for group in groups[1:]):
        raise ValueError("shared comparison requires the same planned keys")
    return {k for k in groups[0] if all(group[k].complete for group in groups)}


def summarize_primary_pair(left, right, case_ids=("B", "C", "D")):
    """Compare one seed, keeping equal case weight and complete-pair coverage."""
    blocks = {}
    for case in case_ids:
        l = {k: v for k, v in left.items() if k[0] == case and k[1] == "primary"}
        r = {k: v for k, v in right.items() if k[0] == case and k[1] == "primary"}
        pair = paired_mean(l, r)
        a, b = failure_rate(l.values()), failure_rate(r.values())
        pair.update(left_failure_pct=a, right_failure_pct=b,
                    failure_difference_pp=b - a if a is not None and b is not None else None)
        blocks[case] = pair

    def mean_if_all(field):
        terms = [v[field] for v in blocks.values()]
        return float(np.mean(terms)) if terms and all(v is not None for v in terms) else None

    return {"by_case": blocks, "failure_difference_pp": mean_if_all("failure_difference_pp"),
            "paired_difference_deg": mean_if_all("difference_right_minus_left_deg")}


def summarize_seeds(values):
    """Report each independent seed value and sample spread over available values."""
    valid = [v for v in values.values() if v is not None]
    return {"by_seed": values, "available_seeds": len(valid),
            "mean": float(np.mean(valid)) if valid else None,
            "sample_sd": float(np.std(valid, ddof=1)) if len(valid) >= 2 else None}
