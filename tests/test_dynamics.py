from dataclasses import replace
from math import cos, sin
from pathlib import Path

import numpy as np
import pytest

from robot_arm_rl.dynamics import energy_j, load_nominal, model_terms, rk4_step, state_derivative
from robot_arm_rl.geometry import joint_positions

NOM = load_nominal(Path(__file__).resolve().parents[1] / "configs/study.json")


def test_mass_positive_definite_and_symmetric():
    rng = np.random.default_rng(42)
    minimum = np.inf
    for q2 in np.r_[0, np.pi, rng.uniform(-np.pi, np.pi, 128)]:
        for p in (NOM, replace(NOM, m2=1.2, mp=0.2)):
            m, _, _, _ = model_terms([0.3, q2], [-1, 0.4], p)
            np.testing.assert_array_equal(m, m.T)
            minimum = min(minimum, np.linalg.eigvalsh(m)[0])
    assert minimum > 0


def test_horizontal_inertia_and_coupling_acceleration():
    m, _, g, _ = model_terms([0, 0], [0, 0], NOM)
    np.testing.assert_allclose(m[[0, 0, 1], [0, 1, 1]],
                               [2 / 3, 5 / 24, 1 / 12], rtol=0, atol=1e-10)
    np.testing.assert_allclose(g, [9.81, 2.4525], rtol=0, atol=1e-10)
    result = state_derivative(np.zeros(4), g + [1, 0], NOM)
    np.testing.assert_allclose(result[2:], [6.857143, -17.142857], rtol=0, atol=1e-5)


@pytest.mark.parametrize(("m2", "mp", "tau", "target"), [
    (1.0, 0.0, [0, 0], -0.975964),
    (1.0, 0.0, [9.81, 2.4525], 0),
    (1.2, 0.0, [9.81, 2.4525], -0.243221),
    (1.2, 0.0, [11.2815, 2.943], 0),
    (1.0, 0.2, [11.772, 3.4335], 0),
])
def test_half_second_gravity_experiment(m2, mp, tau, target):
    p = replace(NOM, m2=m2, mp=mp)
    z = np.zeros(4, dtype=np.float64)
    for _ in range(250):
        z = rk4_step(z, tau, p, 0.002)
    y = joint_positions(z[:2], [p.L1, p.L2])[-1, 1]
    assert y == pytest.approx(target, abs=1e-3)
    if target == 0:
        assert np.linalg.norm(z[2:]) < 1e-8


def test_payload_jacobian_and_independent_empty_inertia():
    q1, q2 = 0.72, -0.58
    u = q1 + q2
    ell1, ell2 = NOM.L1, NOM.L2
    j1 = np.array([[-ell1 / 2 * sin(q1), 0], [ell1 / 2 * cos(q1), 0]])
    j2 = np.array([[-ell1 * sin(q1) - ell2 / 2 * sin(u), -ell2 / 2 * sin(u)],
                   [ell1 * cos(q1) + ell2 / 2 * cos(u), ell2 / 2 * cos(u)]])
    jtip = np.array([[-ell1 * sin(q1) - ell2 * sin(u), -ell2 * sin(u)],
                     [ell1 * cos(q1) + ell2 * cos(u), ell2 * cos(u)]])
    empty_m, _, empty_g, _ = model_terms([q1, q2], [0, 0], NOM)
    i1, i2 = NOM.m1 * ell1**2 / 12, NOM.m2 * ell2**2 / 12
    expected_m = NOM.m1 * (j1.T @ j1) + NOM.m2 * (j2.T @ j2)
    expected_m += np.array([[i1 + i2, i2], [i2, i2]])
    np.testing.assert_allclose(empty_m, expected_m, rtol=0, atol=1e-13)
    np.testing.assert_allclose(empty_g, NOM.g * (NOM.m1 * j1[1] + NOM.m2 * j2[1]),
                               rtol=0, atol=1e-13)
    loaded_m, _, loaded_g, _ = model_terms([q1, q2], [0, 0], replace(NOM, mp=0.2))
    np.testing.assert_allclose(loaded_m - empty_m, 0.2 * (jtip.T @ jtip),
                               rtol=0, atol=1e-13)
    np.testing.assert_allclose(loaded_g - empty_g, 0.2 * NOM.g * jtip[1],
                               rtol=0, atol=1e-13)


def _energy_trace(p, dt):
    z = np.zeros(4, dtype=np.float64)
    energies = [energy_j(z, p)]
    for _ in range(round(4 / dt)):
        z = rk4_step(z, [0, 0], p, dt)
        energies.append(energy_j(z, p))
    return np.asarray(energies)


def test_energy_conservation_and_step_halving():
    p = replace(NOM, b1=0, b2=0)
    coarse, fine = (_energy_trace(p, dt) for dt in (0.002, 0.001))
    coarse_error = np.max(np.abs(coarse - coarse[0]))
    fine_error = np.max(np.abs(fine - fine[0]))
    assert coarse_error < 1e-5
    assert coarse_error >= 8 * fine_error


def test_friction_dissipates_energy():
    trace = _energy_trace(NOM, 0.002)
    assert trace[-1] < trace[0] - 1
    assert np.max(np.diff(trace)) <= 1e-7


def test_invalid_physical_parameters_and_step():
    with pytest.raises(ValueError):
        replace(NOM, mp=-0.1)
    with pytest.raises(ValueError):
        rk4_step(np.zeros(4), [0, 0], NOM, 0)
