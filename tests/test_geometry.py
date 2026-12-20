import json
from pathlib import Path

import numpy as np
import pytest

from robot_arm_rl.geometry import joint_positions

CONFIG = Path(__file__).resolve().parents[1] / "configs/study.json"
LENGTHS = json.loads(CONFIG.read_text())["geometry"]["link_lengths_m"]


@pytest.mark.parametrize(("q_deg", "tip"), [
    ([0, 0], [1, 0]),
    ([90, 0], [0, 1]),
    ([0, 90], [0.5, 0.5]),
    ([90, 90], [-0.5, 0.5]),
])
def test_four_reference_poses(q_deg, tip):
    points = joint_positions(np.deg2rad(q_deg), LENGTHS)
    assert points.shape == (3, 2)
    np.testing.assert_array_equal(points[0], [0, 0])
    np.testing.assert_allclose(points[-1], tip, atol=1e-10, rtol=0)


def test_lengths_preserved_for_256_poses():
    rng = np.random.default_rng(42)
    for q in rng.uniform(-np.pi, np.pi, size=(256, 2)):
        points = joint_positions(q, LENGTHS)
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1),
                                   LENGTHS, atol=1e-12, rtol=0)


def test_independent_links_and_clockwise_sign():
    np.testing.assert_allclose(joint_positions([-np.pi / 2, np.pi / 2], [0.3, 0.9]),
                               [[0, 0], [0, -0.3], [0.9, -0.3]], atol=1e-12)


@pytest.mark.parametrize(("q", "lengths"), [
    ([0], LENGTHS), ([0, np.nan], LENGTHS), ([0, 0], [0.5, 0]), ([0, 0], [np.inf, 1]),
])
def test_invalid_geometry_inputs(q, lengths):
    with pytest.raises(ValueError):
        joint_positions(q, lengths)
