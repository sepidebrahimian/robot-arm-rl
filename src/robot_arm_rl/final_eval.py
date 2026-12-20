"""Frozen paired evaluation with durable per-episode shards."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import gymnasium
import numpy as np
from stable_baselines3 import DDPG
import stable_baselines3
import torch

from robot_arm_rl.controllers import load_controller
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.evaluate import run_episode
from robot_arm_rl.scenarios import read_scenarios, reference_for, sha256

KEY = ("study_id", "method", "seed_id", "path_id", "case_id", "start_id")
METHODS = {"nominal": "ddpg_nominal", "randomized": "ddpg_randomized"}
FINAL_SOURCE = "2c60e5e5e4445f752eeaccc135fa69ed1c01cd47"
PROTOCOL = "1693ffed66ab8309e860b0b061a33b892d5dc477"

def digest(path):
    return sha256(path.read_bytes())

def require(flag, message):
    if not flag:
        raise ValueError(message)

def git(root, *args):
    return subprocess.check_output(["git", *args], text=True, cwd=root).strip()

def load_plan(config, models, root):
    data = json.loads(config.read_text())
    settings, design = data["training"], data["design"]
    frozen = json.loads((config.parent / "scenario_hashes.json").read_text())
    for name in ("test_cases.csv", "test_starts.csv", "validation.csv"):
        require(digest(config.parent / name) == frozen[name], f"scenario hash: {name}")
    for path in (config, models, config.parent / "test_cases.csv", config.parent / "scenario_hashes.json"):
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        contents = subprocess.check_output(["git", "show", f"{FINAL_SOURCE}:{relative}"], cwd=root)
        require(sha256(contents) == digest(path), f"frozen input differs from S08: {relative}")
    for module in ("metrics", "scenarios", "env", "dynamics", "controllers", "reference"):
        path = f"src/robot_arm_rl/{module}.py"
        require(sha256(subprocess.check_output(["git", "show", f"{PROTOCOL}:{path}"], cwd=root))
                == digest(root / path), f"frozen module differs from S06: {module}")
    cases = read_scenarios(config.parent / "test_cases.csv")
    require(len(cases) == len({row.key for row in cases}) == 120, "120 distinct cases required")
    with (config.parent / "test_starts.csv").open(newline="") as file:
        starts = {int(r["start_id"]): (float(r["offset1_deg"]), float(r["offset2_deg"]))
                  for r in csv.DictReader(file)}
    require({c.key for c in cases} == {(k, p, i) for k in design["test_parameters"]
            for p in ("primary", "transfer") for i in range(1, 11)}, "unexpected case keys")
    for case in cases:
        require(case.values == tuple(design["test_parameters"][case.case_id]) and
                case.offsets_deg == starts[case.start_id], f"wrong scenario: {case.key}")
    manifest = json.loads(models.read_text())
    require(manifest["study_id"] == settings["study_id"], "study ID differs")
    versions = {"numpy": np.__version__, "gymnasium": gymnasium.__version__,
                "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__}
    model_rows = manifest["models"]
    expected = {(g, s) for g in METHODS for s in settings["training_seeds"]}
    require(len(model_rows) == 6 and {(r["group"], r["seed"]) for r in model_rows} == expected,
            "exactly six valid model keys required")
    policies = [("ct", "none", None)]
    for row in model_rows:
        model = root / row["path"]
        model.resolve().relative_to((root / "reports/models").resolve())
        require(row["status"] == "selected" and row["study_commit"] == PROTOCOL and
                row["config_sha256"] == digest(config) and row["validation_sha256"] == frozen["validation.csv"] and
                row["dependencies"] == versions and row["python"] == platform.python_version() and
                digest(model) == row["model_sha256"], f"model provenance mismatch: {row['path']}")
        expected_source = PROTOCOL if row["group"] == "nominal" else "5816dff5d1587aed437b20f759c294c290b6c805"
        require(row["code_commit"] == expected_source, f"unexpected training source: {row['path']}")
        subprocess.run(["git", "diff", "--exit-code", PROTOCOL, row["code_commit"], "--", "src", "configs"],
                       cwd=root, check=True)
        policies.append((METHODS[row["group"]], str(row["seed"]), model))
    guard = {"study_id": settings["study_id"], "frozen_protocol": PROTOCOL, "model_source": FINAL_SOURCE,
             "scenario_sha256": frozen["test_cases.csv"], "config_sha256": digest(config),
             "selection_sha256": digest(models), "metric_sha256": digest(root/"src/robot_arm_rl/metrics.py"),
             "models": model_rows, "versions": versions, "device": "cpu",
             "limits_nm": data["controller"]["limits_nm"], "physics_step_s": data["timing"]["physics_step_s"]}
    return guard, cases, policies

def emit_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def emit_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def pairs(rows):
    grouped = {(r["method"], r["seed_id"], r["path_id"], r["case_id"], r["start_id"]): r for r in rows}
    keys = sorted({(r["path_id"], r["case_id"], r["start_id"]) for r in rows})
    compare = [("ddpg_nominal", "ddpg_randomized"), ("ct", "ddpg_nominal"), ("ct", "ddpg_randomized"),
               ("ct+ddpg_nominal+ddpg_randomized", "all_three")]
    out = []
    for seed in ("11", "22", "33"):
        for path, case, start in keys:
            by = {m: grouped[m, ("none" if m == "ct" else seed), path, case, start]
                  for m in ("ct", "ddpg_nominal", "ddpg_randomized")}
            for l, r in compare:
                required = (l, r) if r != "all_three" else tuple(by)
                failed = [f"{m}:{by[m]['reason']}" for m in required if not by[m]["complete"]]
                entry = {"seed_id": seed, "path_id": path, "case_id": case, "start_id": start,
                         "left": l, "right": r, "shared": not failed, "excluded": int(bool(failed)),
                         "exclusion": ";".join(failed)}
                for metric in ("rmse1_deg", "rmse2_deg", "peak1_deg", "peak2_deg", "joint_score_deg",
                               "effort_nm2_s", "near_limit_pct"):
                    entry["delta_"+metric] = None if failed or r == "all_three" else by[r][metric] - by[l][metric]
                out.append(entry)
    return out

def evaluate(config, models, output, root, *, check_only=False):
    guard, cases, policies = load_plan(config, models, root)
    if check_only:
        print(f"Preflight passed: {len(policies)} policies × {len(cases)} cases; no policy rollouts")
        return
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    identity = output / "identity.json"
    if identity.exists():
        require(json.loads(identity.read_text()) == guard, "resume identity mismatch")
    else:
        require(not any(output.iterdir()), "refusing to resume an unidentified output")
        emit_json(identity, guard)
    run_start = time.monotonic()
    run_meta = {"code_commit": git(root, "rev-parse", "HEAD"), "runner_sha256": digest(Path(__file__)),
                "platform": platform.platform(terse=True), "command": ["python", "-m", "robot_arm_rl.evaluate", *sys.argv[1:]],
                "status": "running", **guard}
    emit_json(output / "run.json", run_meta)
    shards = output / "shards"
    shards.mkdir(exist_ok=True)
    all_rows, files = [], []
    resumed = 0
    for method, seed, path in policies:
        prototype = DirectTorqueEnv(config)
        controller = load_controller(config, prototype.nominal) if path is None else None
        net = DDPG.load(path, device="cpu") if path else None
        if controller:
            action = lambda _obs, env: controller.command(env.state, env.reference.at(env.time_s))[0] / env.limits_nm
        else:
            action = lambda obs, _env: net.predict(obs, deterministic=True)[0]
        for case in cases:
            key = dict(zip(KEY, (guard["study_id"], method, seed, case.path_id, case.case_id, case.start_id)))
            params = {name: value for name, value in zip(
                ("m1_kg", "m2_kg", "b1_nm_s_rad", "b2_nm_s_rad", "mp_kg", "offset1_deg", "offset2_deg"),
                (*case.values, *case.offsets_deg))}
            shard = shards / f"{method}-{seed}-{case.path_id}-{case.case_id}-{case.start_id:02}.json.gz"
            if shard.exists():
                with gzip.open(shard, "rt", encoding="utf-8") as file:
                    doc = json.load(file)
                require(doc["identity"] == digest(identity) and all(doc["episode"][k] == v for k,v in key.items()),
                        f"bad resume shard: {shard.name}")
                for k,v in params.items():
                    require(doc["episode"][k] == v, f"resume physics: {shard.name}")
                from robot_arm_rl.final_verify import verify_episode
                verify_episode(doc["episode"], doc["steps"], guard)
                resumed += 1
            else:
                steps = []
                env = DirectTorqueEnv(config)
                def capture(_obs0, _obs1, reward, terminated, truncated, info):
                    require(all(info["physical_params"][k] == v for k, v in
                                zip(("m1", "m2", "b1", "b2", "mp"), case.values)), "runtime physics mismatch")
                    steps.append({**key, "decision_idx": info["decision_count"], "t0_s": info["time_before_s"],
                                  "t1_s": info["time_s"], "substeps": info["substeps"],
                                  "state0_rad_rad_s": info["state_before"].tolist(),
                                  "state1_rad_rad_s": info["state_after"].tolist(),
                                  "ref0_rad_rad_s_rad_s2": np.concatenate(info["reference_before"]).tolist(),
                                  "ref1_rad_rad_s_rad_s2": np.concatenate(info["reference_after"]).tolist(),
                                  "action_raw": info["action_before_clip"].tolist(),
                                  "action_applied": info["action_applied"].tolist(), "torque_nm": info["torque_nm"].tolist(),
                                  "q_error_rad": info["q_error_rad"].tolist(),
                                  "dq_error_rad_s": info["dq_error_rad_s"].tolist(), "reward": reward,
                                  "reward_terms": info["reward_terms"], "terminated": terminated,
                                  "truncated": truncated, "reason": info["end_reason"]})
                metrics = asdict(run_episode(env, config, case, action, on_step=capture))
                for name in ("rmse", "peak"):
                    vec = metrics.pop(name+"_deg") or (None, None)
                    metrics.update({f"{name}{idx}_deg": value for idx,value in enumerate(vec, 1)})
                initial = np.r_[reference_for(case.path_id, config).at(0.0)[0] + np.deg2rad(case.offsets_deg), [0.,0.]]
                require(np.array_equal(steps[0]["state0_rad_rad_s"], initial), "runtime start differs")
                row = {**key, **params, **metrics, "q1_start_rad": float(initial[0]), "q2_start_rad": float(initial[1]),
                       "dq1_start_rad_s": 0.0, "dq2_start_rad_s": 0.0, "return": sum(s["reward"] for s in steps),
                       "max_observed_speed_rad_s": max(abs(x) for s in steps for x in s["state1_rad_rad_s"][2:])}
                doc = {"identity": digest(identity), "episode": row, "steps": steps}
                tmp = shard.with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as file:
                    json.dump(doc, file, allow_nan=False, separators=(",", ":"))
                tmp.replace(shard)
            all_rows.append(doc["episode"])
            files.append(shard)
        print(f"{method}/{seed}: {len(cases)} episodes accounted for", flush=True)
    require(len(all_rows) == 840 and set(shards.glob("*.json.gz")) == set(files), "unexpected final shards")
    emit_csv(output/"episodes.csv", all_rows)
    emit_csv(output/"pairs.csv", pairs(all_rows))
    with gzip.open(output/"steps.jsonl.tmp", "wt", encoding="utf-8") as out:
        for path in files:
            with gzip.open(path, "rt", encoding="utf-8") as inp:
                for step in json.load(inp)["steps"]:
                    out.write(json.dumps(step, allow_nan=False, separators=(",", ":"))+"\n")
    (output/"steps.jsonl.tmp").replace(output/"steps.jsonl.gz")
    emit_json(output/"run.json", {**run_meta, "status": "complete", "attempts": len(all_rows),
                                "resumed": resumed, "elapsed_s": time.monotonic() - run_start})
    manifest = {}
    for name in ("identity.json", "run.json", "episodes.csv", "pairs.csv", "steps.jsonl.gz"):
        p = output/name
        manifest[name] = {"sha256": digest(p), "bytes": p.stat().st_size,
                          "origin": "frozen held-out evaluations", "study_id": guard["study_id"]}
    emit_json(output/"manifest.json", manifest)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["final"], required=True)
    parser.add_argument("--models", type=Path, default=Path("reports/models.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/direct-torque-v1/final"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    evaluate(args.config, args.models, args.output, root, check_only=args.check_only)
