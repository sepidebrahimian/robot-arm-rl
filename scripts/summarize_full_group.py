"""Audit all 60 snapshots and 720 validation episodes before final evaluation."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/study.json"

def need(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("nominal", "randomized"))
    parser.add_argument("--run-root", type=Path)
    args = parser.parse_args()
    settings = read(CONFIG)["training"]
    run_root = args.run_root or ROOT / "runs" / settings["study_id"]
    val_file = CONFIG.with_name("validation.csv")
    val_hash = sha(val_file)
    need(val_hash == read(CONFIG.with_name("scenario_hashes.json"))["validation.csv"], "validation hash")
    with val_file.open(newline="") as f:
        cases = [row["case_id"] for row in csv.DictReader(f)]
    need(len(cases) == len(set(cases)) == 12, "invalid validation cases")
    commit = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "-n", "1", "--format=%H", "--", "reports/stages/S06.md"],
        cwd=ROOT, text=True).strip()
    need(bool(commit), "missing S06 commit")
    subprocess.run(["git", "diff", "--exit-code", commit, "--", "src", "configs"], cwd=ROOT, check=True)
    steps = list(range(settings["checkpoint_interval"], settings["full_timesteps"] + 1,
                       settings["checkpoint_interval"]))
    selections, validation, checkpoints, copies = [], [], [], []
    for seed in settings["training_seeds"]:
        run = run_root / args.group / str(seed)
        meta = read(run / "run.json")
        for key, expected in {
            "group": args.group, "seed": seed, "study_id": settings["study_id"], "mode": "full",
            "state": "complete", "decisions": steps[-1], "updates": steps[-1] - settings["learning_starts"],
            "config_sha256": sha(CONFIG), "validation_sha256": val_hash, "study_commit": commit,
            "device": settings["device"], "torch_threads": settings["torch_threads"],
        }.items():
            need(meta[key] == expected, f"{seed}: invalid {key}")
        subprocess.run(["git", "diff", "--exit-code", commit, meta["source_commit"], "--", "src", "configs"],
                       cwd=ROOT, check=True)
        record = read(run / "selection.json")
        rows = record["checkpoints"]
        need([r["step"] for r in rows] == steps, f"{seed}: unexpected checkpoints")
        for row in rows:
            step = row["step"]
            need(row["model"] == f"checkpoints/{step:06}.zip", f"{seed}/{step}: model path")
            need(sha(run / row["model"]) == row["model_sha256"], f"{seed}/{step}: model hash")
            need(row["updates"] == max(0, step-settings["learning_starts"]), f"{seed}/{step}: updates")
            need([e["case_id"] for e in row["validation"]] == cases, f"{seed}/{step}: validation keys")
            scores = [e["joint_score_deg"] for e in row["validation"] if e["complete"] is True]
            need(all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in scores),
                 f"{seed}/{step}: invalid joint scores")
            need(row["failure_count"] == 12 - len(scores), f"{seed}/{step}: failure count")
            claim = row["complete_mean_error_deg"]
            need((claim is None) if not scores else
                 (isinstance(claim, (int, float)) and math.isclose(mean(scores), claim, abs_tol=1e-12)),
                 f"{seed}/{step}: joint mean")
            checkpoints.append({"seed": seed, **{k: v for k, v in row.items() if k != "validation"}})
            validation.extend({"seed": seed, "step": step, **e} for e in row["validation"])
        eligible = [r for r in rows if r["complete_mean_error_deg"] is not None]
        selected = min(eligible, key=lambda a: (a["failure_count"], a["complete_mean_error_deg"], a["step"]),
                       default=None)
        need(selected == record["selected"], f"{seed}: selection disagreement")
        need(meta["selected_step"] == (selected["step"] if selected else None), f"{seed}: wrong selected_step")
        entry = {"group": args.group, "seed": seed, "status": "selected" if selected else "no_valid_checkpoint",
                 "code_commit": meta["source_commit"], "study_commit": commit,
                 "config_sha256": sha(CONFIG), "validation_sha256": val_hash,
                 "dependencies": meta["versions"], "python": meta["python"], "selected_step": meta["selected_step"]}
        if selected:
            model = run / selected["model"]
            actual = json.loads(subprocess.check_output(
                [sys.executable, "-m", "robot_arm_rl.train", "--config", str(CONFIG), "--probe-model", str(model)],
                cwd=ROOT, text=True))
            expected = read(run / "reload_probe.json")
            need(actual["episode_trace_sha256"] == expected["episode_trace_sha256"], f"{seed}: reload trajectory")
            need(len(actual["actions"]) == len(expected["actions"]) == 3 and
                 all(len(observed) == len(reference) == 2 and
                     all(math.isclose(x, y, rel_tol=0, abs_tol=1e-5) for x, y in zip(observed, reference))
                     for observed, reference in zip(actual["actions"], expected["actions"])),
                 f"{seed}: reload actions")
            path = Path("reports/models") / args.group / f"seed-{seed}-{selected['step']}.zip"
            entry.update({"path": path.as_posix(), "model_sha256": selected["model_sha256"],
                          "validation_failures": selected["failure_count"],
                          "mean_complete_joint_score_deg": selected["complete_mean_error_deg"]})
            copies.append((model, ROOT / path, selected["model_sha256"]))
        selections.append(entry)
    need(len(checkpoints) == 60 and len(validation) == 720 and len(selections) == 3, "group counts")
    for model, destination, digest in copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model, destination)
        need(sha(destination) == digest, f"copy integrity: {destination.name}")
    reports = ROOT / "reports"
    for suffix, rows in (("checkpoints", checkpoints), ("validation", validation)):
        table = reports / "tables" / f"{args.group}_{suffix}.csv"
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with table.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    manifest = reports / "models.json"
    old = read(manifest)["models"] if manifest.exists() else []
    write(manifest, {"study_id": settings["study_id"], "models":
                     sorted([r for r in old if r["group"] != args.group] + selections,
                            key=lambda r: (r["group"], r["seed"]))})
    print(json.dumps({"group": args.group, "checkpoints": len(checkpoints),
                      "validation_episodes": len(validation), "selected": selections}, ensure_ascii=False))

if __name__ == "__main__":
    main()
