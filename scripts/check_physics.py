"""Run independent physical checks and save evidence for S02."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from robot_arm_rl.config import load_timing
from robot_arm_rl.dynamics import energy_j, load_nominal, model_terms, rk4_step, state_derivative
from robot_arm_rl.geometry import joint_positions


def trajectory(p, tau, dt, duration):
    steps = round(duration / dt)
    z = np.zeros((steps + 1, 4), dtype=np.float64)
    for i in range(steps):
        z[i + 1] = rk4_step(z[i], tau, p, dt)
    times = dt * np.arange(steps + 1)
    if not np.isfinite(z).all() or abs(times[-1] - duration) > 1e-12:
        raise RuntimeError("invalid physical trajectory")
    return times, z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    args = parser.parse_args()
    p = load_nominal(args.config)
    dt = float(load_timing(args.config).physics_step_s)
    heavy = replace(p, m2=1.2)
    loaded = replace(p, mp=0.2)
    unfrictioned = replace(p, b1=0, b2=0)
    cases = (
        ("Nominal, no torque", p, [0, 0], -0.975964),
        ("Nominal, matched", p, [9.81, 2.4525], 0),
        ("Heavy, nominal command", heavy, [9.81, 2.4525], -0.243221),
        ("Heavy, matched", heavy, [11.2815, 2.943], 0),
        ("Payload, matched", loaded, [11.772, 3.4335], 0),
    )

    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "s02"})
    fig, (ay, ae) = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    rows = []
    for label, model, tau, expected in cases:
        t, z = trajectory(model, tau, dt, 0.5)
        ys = np.array([joint_positions(q[:2], [model.L1, model.L2])[-1, 1] for q in z])
        speed = float(np.linalg.norm(z[-1, 2:]))
        error = abs(ys[-1] - expected)
        if error > 1e-3 or (expected == 0 and speed >= 1e-8):
            raise RuntimeError(f"Gravity check did not pass: {label}")
        rows.append((label, len(t) - 1, *tau, expected, ys[-1], error, speed))
        if expected != 0:
            ay.plot(t, ys, label=label)
    ay.axhline(0, color="0.35", ls=":", label="All 3 matched cases")
    ay.set(xlabel="Time (s)", ylabel="Tip height (m)", title="Gravity and compensation")
    ay.legend(fontsize=8)
    ay.grid(alpha=0.25)

    errors = []
    for step in (dt, dt / 2):
        t, z = trajectory(unfrictioned, [0, 0], step, 4)
        delta = np.array([energy_j(x, unfrictioned) for x in z])
        delta -= delta[0]
        errors.append(float(np.max(np.abs(delta))))
        ae.plot(t, delta * 1e6, label=f"Step {step:g} s")
    if errors[0] >= 1e-5 or errors[1] <= 0 or errors[0] / errors[1] < 8:
        raise RuntimeError("Energy convergence check did not pass")
    t, z = trajectory(p, [0, 0], dt, 4)
    damped_change = energy_j(z[-1], p) - energy_j(z[0], p)
    if damped_change >= 0:
        raise RuntimeError("Energy did not dissipate with friction")
    ae.set(xlabel="Time (s)", ylabel="Energy drift (µJ)", title="Zero torque and friction")
    ae.legend()
    ae.grid(alpha=0.25)
    inertia, _, gravity, _ = model_terms([0, 0], [0, 0], p)
    accel = state_derivative(np.zeros(4), gravity + [1, 0], p)[2:]
    summary = {
        "horizontal_inertia_kg_m2": inertia.tolist(),
        "horizontal_gravity_nm": gravity.tolist(),
        "coupling_acceleration_rad_s2": accel.tolist(),
        "energy_steps_s": [dt, dt / 2],
        "max_energy_drift_j": errors,
        "improvement_factor": errors[0] / errors[1],
        "damped_net_change_j": damped_change,
    }

    table, figure, runs = Path("reports/tables"), Path("reports/figures"), Path("runs")
    for folder in (table, figure, runs):
        folder.mkdir(parents=True, exist_ok=True)
    with (table / "s02_gravity.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("case", "steps", "tau1_nm", "tau2_nm", "target_tip_y_m",
                         "tip_y_m", "abs_error_m", "final_speed_rad_s"))
        writer.writerows(rows)
    (table / "s02_energy.json").write_text(json.dumps(summary, indent=2) + "\n")
    svg_path = figure / "s02_physics.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    svg = svg_path.read_text(encoding="utf-8")
    svg_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                        encoding="utf-8")
    fig.savefig(runs / "s02_physics.png", dpi=135)
    plt.close(fig)
    print(f"Gravity cases: {len(rows)}, final heights {[float(r[5]) for r in rows]}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
