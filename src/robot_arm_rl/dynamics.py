"""Float64 rigid-body dynamics and zero-order-held RK4 integration."""

from dataclasses import dataclass
import json
from math import cos, isfinite, sin
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class PhysicalParams:
    """Lengths (m), masses (kg), viscous friction (N m s/rad), gravity (m/s²)."""

    L1: float
    L2: float
    m1: float
    m2: float
    b1: float
    b2: float
    g: float
    mp: float

    def __post_init__(self) -> None:
        positive = (self.L1, self.L2, self.m1, self.m2, self.g)
        nonnegative = (self.b1, self.b2, self.mp)
        if any(not isfinite(x) or x <= 0 for x in positive) or any(
            not isfinite(x) or x < 0 for x in nonnegative
        ):
            raise ValueError("invalid physical parameters")


def load_nominal(config_path: str | Path) -> PhysicalParams:
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    l1, l2 = data["geometry"]["link_lengths_m"]
    return PhysicalParams(L1=l1, L2=l2, **data["physical_nominal"])


def model_terms(q: ArrayLike, dq: ArrayLike, p: PhysicalParams) -> tuple[Vector, ...]:
    """Return inertia, Coriolis/centrifugal, gravity, and friction terms."""
    q1, q2 = q
    v1, v2 = dq
    r1, r2 = p.L1 / 2, p.L2 / 2
    i1 = p.m1 * p.L1**2 / 12
    i2 = p.m2 * p.L2**2 / 12
    a2 = p.m2 * r2 + p.mp * p.L2
    j2 = i2 + p.m2 * r2**2 + p.mp * p.L2**2
    k = p.L1 * a2
    kc = k * cos(q2)
    h = k * sin(q2)
    m11 = i1 + p.m1 * r1**2 + (p.m2 + p.mp) * p.L1**2 + j2 + 2 * kc
    m12 = j2 + kc
    inertia = np.array([[m11, m12], [m12, j2]], dtype=np.float64)
    coupling = np.array([-h * (2 * v1 * v2 + v2**2), h * v1**2], dtype=np.float64)
    gravity2 = p.g * a2 * cos(q1 + q2)
    gravity1 = p.g * (p.m1 * r1 + (p.m2 + p.mp) * p.L1) * cos(q1) + gravity2
    gravity = np.array([gravity1, gravity2], dtype=np.float64)
    friction = np.array([p.b1 * v1, p.b2 * v2], dtype=np.float64)
    return inertia, coupling, gravity, friction


def state_derivative(z: ArrayLike, tau: ArrayLike, p: PhysicalParams) -> Vector:
    """State order is [q1,q2,dq1,dq2], with torque [tau1,tau2] in N m."""
    q1, q2, v1, v2 = z
    inertia, coupling, gravity, friction = model_terms((q1, q2), (v1, v2), p)
    a1, a2 = np.linalg.solve(inertia, tau - coupling - gravity - friction)
    return np.array([v1, v2, a1, a2], dtype=np.float64)


def rk4_step(z: ArrayLike, tau: ArrayLike, p: PhysicalParams, dt: float) -> Vector:
    """Advance the plant with fixed torque and fresh model terms at each stage."""
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    state = np.asarray(z, dtype=np.float64)
    u = np.asarray(tau, dtype=np.float64)
    h = dt / 2
    k1 = state_derivative(state, u, p)
    k2 = state_derivative(state + h * k1, u, p)
    k3 = state_derivative(state + h * k2, u, p)
    k4 = state_derivative(state + dt * k3, u, p)
    return state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def energy_j(z: ArrayLike, p: PhysicalParams) -> float:
    """Mechanical energy relative to the horizontal link configuration."""
    state = np.asarray(z, dtype=np.float64)
    q1, q2, _, _ = state
    dq = state[2:]
    inertia, _, _, _ = model_terms(state[:2], dq, p)
    a2 = p.m2 * p.L2 / 2 + p.mp * p.L2
    proximal = p.m1 * p.L1 / 2 + (p.m2 + p.mp) * p.L1
    return float(0.5 * (dq @ inertia @ dq) + p.g * (proximal * sin(q1) + a2 * sin(q1 + q2)))
