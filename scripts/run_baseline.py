"""Produce the S03 reference baseline, numerical sweep and trace evidence."""

import argparse
import csv
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from robot_arm_rl.baseline import simulate_baseline
from robot_arm_rl.config import Timing, load_timing
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.dynamics import load_nominal
from robot_arm_rl.reference import load_reference


def write_trace(path, run):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("decision", "t_start_s", "t_end_s", "q1_rad", "q2_rad",
                         "dq1_rad_s", "dq2_rad_s", "qr1_rad", "qr2_rad",
                         "raw_tau1_nm", "raw_tau2_nm", "tau1_nm", "tau2_nm"))
        for k, u in enumerate(run.applied_torque):
            writer.writerow((k, *run.time_s[k:k+2], *run.states[k+1], *run.target_q[k+1],
                             *run.raw_torque[k], *u))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    args = parser.parse_args()
    clock, nominal, reference = (f(args.config) for f in (load_timing, load_nominal, load_reference))
    controller = load_controller(args.config, nominal)
    cases = {"nominal": nominal, "heavy_link2": replace(nominal, m2=1.2)}
    raw, table, figures = Path("runs/s03"), Path("reports/tables"), Path("reports/figures")
    for folder in (raw, table, figures):
        folder.mkdir(parents=True, exist_ok=True)
    results, sweep = {}, []
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "s03"})
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.7), sharex=True, layout="constrained")
    for (name, plant), ls in zip(cases.items(), ("-", "--"), strict=True):
        run = simulate_baseline(reference, controller, plant, clock)
        results[name] = run.summary()
        write_trace(raw / f"{name}.csv", run)
        for j in range(2):
            axq, axe, axt = axes[:, j]
            ts = run.time_s
            if name == "nominal":
                axq.plot(ts, np.rad2deg(run.target_q[:, j]), ":", color="0.35", label="Reference")
                limit = controller.limits_nm[j]
                axt.axhline(limit, color="0.5", ls=":", label="Torque limits")
                axt.axhline(-limit, color="0.5", ls=":")
            axq.plot(ts, np.rad2deg(run.states[:, j]), ls, label=name)
            axe.plot(ts[1:], run.errors_deg[:, j], ls, label=name)
            axt.step(ts, np.r_[run.applied_torque[:, j], run.applied_torque[-1, j]],
                     where="post", ls=ls, label=name)
            axq.set(title=f"Joint {j + 1}", ylabel="Angle (deg)")
            axe.set(ylabel="Error (deg)")
            axt.set(xlabel="Time (s)", ylabel="Applied torque (N m)")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    for ms in (40, 20, 10, 5):
        sweep_clock = Timing(Decimal("0.001"), Decimal(ms) / 1000, Decimal("4"))
        row = {"decision_ms": ms}
        for name, plant in cases.items():
            r = simulate_baseline(reference, controller, plant, sweep_clock)
            row[name] = r.summary()["rmse_deg"][1]
        sweep.append(row)
    summary = {"primary": results, "elbow_rmse_sweep_deg": sweep}
    dump = json.dumps(summary, indent=2)
    (table / "s03_baseline.json").write_text(dump + "\n")
    svg_path = figures / "s03_baseline.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    svg = svg_path.read_text(encoding="utf-8")
    svg_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                        encoding="utf-8")
    fig.savefig(raw / "baseline.png", dpi=125)
    plt.close(fig)
    print(dump)


if __name__ == "__main__":
    main()
