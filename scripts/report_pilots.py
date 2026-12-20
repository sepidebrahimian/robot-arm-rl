"""Validate completed pilot records and render the training diagnostics."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/direct-torque-v1-pilot"))
    args = parser.parse_args()
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "s06"})
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True, layout="constrained")
    tracks = (("duration_s", "Episode duration (s)"), ("reward", "Return"),
              ("failure", "Physical failure"), ("near_limit_pct", "Near torque limits (%)"),
              ("prefix1_deg", "Joint 1 prefix RMSE (deg)"), ("prefix2_deg", "Joint 2 prefix RMSE (deg)"))
    stats = {}
    for group, style in zip(("nominal", "randomized"), ("-", "--"), strict=True):
        folder = args.root / group / "101"
        manifest = json.loads((folder / "run.json").read_text())
        record = json.loads((folder / "selection.json").read_text())
        audit = json.loads((folder / "replay_audit.json").read_text())
        episodes = json.loads((folder / "episodes.json").read_text())
        if manifest["state"] != "complete" or manifest["decisions"] != 10000 or manifest["updates"] != 5000:
            raise RuntimeError(f"incomplete pilot for {group}")
        checks = record["checkpoints"]
        if len(checks) != 2 or any(len(c["validation"]) != 12 for c in checks):
            raise RuntimeError(f"unverified validation record: {group}")
        if not {"continuation", "failure"}.issubset(audit):
            raise RuntimeError(f"continuation and failure replay evidence is missing: {group}")
        losses = {}
        with (folder / "progress.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for name in ("train/actor_loss", "train/critic_loss"):
            vals = [float(r[name]) for r in rows if r.get(name)]
            if not vals or not all(math.isfinite(v) for v in vals):
                raise RuntimeError(f"missing or nonfinite loss: {group} {name}")
            losses[name] = {"samples": len(vals), "last": vals[-1]}
        for ax, (key, label) in zip(axes.flat, tracks, strict=True):
            end = [ep["end_step"] for ep in episodes]
            if key.startswith("prefix"):
                j = int(key[6]) - 1
                values = [ep["prefix_rmse_deg"][j] for ep in episodes]
            else:
                values = [ep[key] for ep in episodes]
            if key == "failure":
                ax.scatter(end, [int(v) for v in values], s=3, alpha=0.45, label=group)
            else:
                ax.plot(end, values, style, lw=0.9, alpha=0.85, label=group)
            ax.set(ylabel=label)
            ax.grid(alpha=0.22)
        selected = record["selected"]
        stats[group] = {
            "decisions": manifest["decisions"], "updates": manifest["updates"],
            "ended_training_episodes": len(episodes),
            "physical_failures": sum(e["failure"] for e in episodes),
            "fit_warmup_s": checks[0]["fit_seconds"],
            "fit_per_1000_after_warmup_s": checks[1]["fit_seconds"] / 5,
            "validation_s": sum(c["validation_seconds"] for c in checks),
            "peak_memory_kib": manifest["peak_memory_kib"], "disk_bytes": manifest["disk_bytes"],
            "max_abs_actor_change": manifest["max_abs_actor_change"],
            "max_abs_critic_change": manifest["max_abs_critic_change"],
            "losses": losses, "audited_replay_types": sorted(audit),
            "replay_evidence": {
                kind: {
                    "slot": row["slot"], "logged_action": row["action"],
                    "buffer_action": row["buffer_action"], "logged_reward": row["reward"],
                    "buffer_reward": row["buffer_reward"], "sampled_done": row["after_sampling_done"],
                    "next_observation_max_abs_error": float(np.max(np.abs(
                        np.asarray(row["next"]) - np.asarray(row["buffer_next"])))),
                }
                for kind, row in audit.items()
            },
            "checkpoint_failures_of_12": [c["failure_count"] for c in checks],
            "selected_step": selected["step"] if selected else None,
            "selected_validation_mean_deg": selected["complete_mean_error_deg"] if selected else None,
            "first_episode": episodes[0], "last_episode": episodes[-1],
            "estimated_full_run_s": checks[0]["fit_seconds"] + 19 * checks[1]["fit_seconds"] +
                                    10 * sum(c["validation_seconds"] for c in checks),
        }
    for ax in axes[-1, :]:
        ax.set(xlabel="Training decisions")
    axes[0, 0].legend()
    ct = json.loads((args.root / "validation_ct.json").read_text())
    if len(ct) != 12 or not all(row["complete"] for row in ct):
        raise RuntimeError("classical validation health check failed")
    summary = {"pilots": stats, "classical_validation_completions": len(ct), "estimated_six_run_s":
               3 * sum(row["estimated_full_run_s"] for row in stats.values())}
    svg = args.root / "s06_pilots.svg"
    svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(args.root / "s06_pilots.png", dpi=125)
    plt.close(fig)
    path = Path("reports/tables/s06_pilots.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    dump = json.dumps(summary, indent=2, allow_nan=False)
    path.write_text(dump + "\n")
    print(dump)


if __name__ == "__main__":
    main()
