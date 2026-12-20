"""Forward kinematics in a vertical Cartesian plane, with SI units."""

from numpy.typing import ArrayLike, NDArray
import numpy as np


def joint_positions(q: ArrayLike, lengths_m: ArrayLike) -> NDArray[np.float64]:
    """Return base, elbow and tip for q=[absolute shoulder, relative elbow]."""
    angles = np.asarray(q, dtype=np.float64)
    lengths = np.asarray(lengths_m, dtype=np.float64)
    if angles.shape != (2,) or not np.isfinite(angles).all():
        raise ValueError("q must be two finite joint angles in radians")
    if lengths.shape != (2,) or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("lengths_m must be two positive finite link lengths")
    headings = np.array([angles[0], angles[0] + angles[1]])
    if not np.isfinite(headings).all():
        raise ValueError("absolute link headings must be finite")
    links = lengths[:, None] * np.column_stack((np.cos(headings), np.sin(headings)))
    return np.vstack((np.zeros((1, 2)), np.cumsum(links, axis=0)))
