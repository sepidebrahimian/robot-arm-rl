"""Generate and validate the four geometry reference poses."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from robot_arm_rl.geometry import joint_positions

POSES = (
    (0, 0, (1.0, 0.0)),
    (90, 0, (0.0, 1.0)),
    (0, 90, (0.5, 0.5)),
    (90, 90, (-0.5, 0.5)),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    parser.add_argument("--table", type=Path, default=Path("reports/tables/s01_geometry.csv"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/s01_geometry.svg"))
    parser.add_argument("--preview", type=Path, default=Path("runs/s01_geometry.png"))
    args = parser.parse_args()
    lengths = json.loads(args.config.read_text())["geometry"]["link_lengths_m"]
    rows = []
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "s01"})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0), layout="constrained")
    for ax, (q1, q2, expected) in zip(axes.flat, POSES, strict=True):
        points = joint_positions(np.deg2rad([q1, q2]), lengths)
        error = float(np.max(np.abs(points[-1] - expected)))
        if error > 1e-10:
            raise RuntimeError(f"pose {(q1, q2)} exceeds tolerance: {error:g} m")
        rows.append((q1, q2, *points[1], *points[2], *expected, error))
        ax.plot(*points.T, "o-", color="#176077", lw=2.5)
        for label, (x, y) in zip(("Base", "Elbow", "Tip"), points, strict=True):
            ax.annotate(label, (x, y), xytext=(5, -12 if label == "Base" else 5),
                        textcoords="offset points", fontsize=8)
        ax.set(title=f"q1={q1}°, q2={q2}°", xlabel="x (m)", ylabel="y (m)",
               xlim=(-0.65, 1.20), ylim=(-0.26, 1.20), aspect="equal")
        ax.grid(alpha=0.25)
    for path in (args.table, args.figure, args.preview):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("q1_deg", "q2_deg", "elbow_x_m", "elbow_y_m", "tip_x_m",
                         "tip_y_m", "expected_x_m", "expected_y_m", "max_error_m"))
        writer.writerows(rows)
    fig.savefig(args.figure, format="svg", metadata={"Date": None})
    svg = args.figure.read_text(encoding="utf-8")
    args.figure.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                           encoding="utf-8")
    fig.savefig(args.preview, dpi=135)
    plt.close(fig)
    print(f"poses={len(rows)}, max coordinate error={max(r[-1] for r in rows):.3g} m")
    print(f"table={args.table}, figure={args.figure}")


if __name__ == "__main__":
    main()
