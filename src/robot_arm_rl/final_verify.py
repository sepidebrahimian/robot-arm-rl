"""Recompute held-out results from raw transitions independently of episode_metrics."""
from __future__ import annotations

import csv
import gzip
import json
import math
from itertools import groupby
from pathlib import Path

KEY = ("study_id", "method", "seed_id", "path_id", "case_id", "start_id")

def check(valid, note):
    if not valid:
        raise ValueError(note)

def near(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9)

def vector(actual, expected):
    return len(actual) == len(expected) and all(near(a,b) for a,b in zip(actual,expected))

def key(row):
    return tuple(str(row[col]) for col in KEY)

def verify_episode(row, steps, identity):
    k = key(row)
    n = len(steps)
    h = identity["physics_step_s"]
    limits = identity["limits_nm"]
    check(n == int(row["n"]) and 1 <= n <= 200, (k,"step count"))
    is_complete = row["complete"] is True or row["complete"] == "True"
    previous_state = [float(row[f]) for f in ("q1_start_rad", "q2_start_rad", "dq1_start_rad_s", "dq2_start_rad_s")]
    previous_ref = None
    clock = effort = ret = 0.0
    near_count = 0
    errors = [[], []]
    for i, step in enumerate(steps, 1):
        is_last = i == n
        check(key(step) == k and step["decision_idx"] == i, (k,i,"key"))
        a, b = step["state0_rad_rad_s"], step["state1_rad_rad_s"]
        r0, r1 = step["ref0_rad_rad_s_rad_s2"], step["ref1_rad_rad_s_rad_s2"]
        check(len(a) == len(b) == 4 and len(r0) == len(r1) == 6 and
              all(math.isfinite(x) for x in (*a,*b,*r0,*r1)), (k,i,"state/reference"))
        check(vector(previous_state,a) and (previous_ref is None or vector(previous_ref,r0)), (k,i,"continuity"))
        previous_state,previous_ref = b,r1
        check(near(clock,step["t0_s"]), (k,i,"start time"))
        dt = step["t1_s"] - clock
        sub = step["substeps"]
        check(type(sub) is int and 1 <= sub <= 10 and (sub == 10 or (is_last and not is_complete))
              and near(dt,h*sub), (k,i,"substeps"))
        clock = step["t1_s"]
        raw = step["action_raw"]
        check(len(raw)==2 and all(math.isfinite(x) for x in raw), (k,i,"raw action"))
        applied = [min(1.0,max(-1.0,x)) for x in raw]
        tau = [a*l for a,l in zip(applied,limits)]
        check(vector(step["action_applied"],applied) and vector(step["torque_nm"],tau) and
              all(abs(v) <= l for v,l in zip(tau,limits)), (k,i,"applied torque"))
        e = [r1[j]-b[j] for j in (0,1)]
        de = [r1[j]-b[j] for j in (2,3)]
        check(vector(step["q_error_rad"],e) and vector(step["dq_error_rad_s"],de), (k,i,"errors"))
        E = sum((x/0.35)**2 for x in e)/2
        V = sum((x/2.0)**2 for x in de)/2
        U = sum(x*x for x in applied)/2
        terminated = is_last and not is_complete
        truncated = is_last and is_complete
        reason = "angle_limit" if max(map(abs,b[:2]))>math.pi else ("speed_limit" if max(map(abs,b[2:]))>8.0 else None)
        if truncated:
            check(n==200 and near(clock,4.0) and reason is None, (k,i,"time limit"))
            reason = "time_limit"
        elif terminated:
            check(reason is not None, (k,i,"failure threshold"))
        else:
            check(reason is None, (k,i,"missing terminal flag"))
        check(step["terminated"] is terminated and step["truncated"] is truncated and step["reason"] == reason,
              (k,i,"termination"))
        rew = math.exp(-E-0.1*V)-0.02*U-10*terminated
        check(all(near(step["reward_terms"][name],val) for name,val in zip(("E","V","U"),(E,V,U)))
              and near(step["reward"],rew), (k,i,"reward"))
        ret += rew
        effort += dt*sum(x*x for x in tau)
        near_count += max(abs(x)/l for x,l in zip(tau,limits))>=0.99
        for j in (0,1):
            errors[j].append(math.degrees(e[j]))
    check(step["reason"]==row["reason"] and near(clock,row["duration_s"]) and near(ret,row["return"]), (k,"summary"))
    metrics = {}
    if is_complete:
        rms = [math.sqrt(math.fsum(x*x for x in err)/n) for err in errors]
        vmax = [max(map(abs,err)) for err in errors]
        metrics = dict(zip(("rmse1_deg","rmse2_deg","peak1_deg","peak2_deg","joint_score_deg",
                            "effort_nm2_s","near_limit_pct"),(*rms,*vmax,sum(rms)/2,effort,100*near_count/n)))
        check(all(near(row[name],value) for name,value in metrics.items()), (k,"independent metrics"))
    else:
        check(all(row[field] in (None,"") for field in ("rmse1_deg","rmse2_deg","peak1_deg","peak2_deg","joint_score_deg",
                                                       "effort_nm2_s","near_limit_pct")), (k,"failure must not have full metrics"))
    return metrics

def verify_files(output, config, models):
    from robot_arm_rl.final_eval import digest, load_plan, pairs
    identity, scenarios, policies = load_plan(config, models, Path(__file__).resolve().parents[2])
    check(identity == json.loads((output/"identity.json").read_text()), "identity mismatch")
    manifest = json.loads((output/"manifest.json").read_text())
    check(set(manifest) == {"identity.json","run.json","episodes.csv","pairs.csv","steps.jsonl.gz"}, "manifest names")
    for name, info in manifest.items():
        p = output/name
        check(digest(p)==info["sha256"] and p.stat().st_size==info["bytes"], f"manifest mismatch: {name}")
    run=json.loads((output/"run.json").read_text())
    check(run["status"]=="complete" and run["attempts"]==840,"run not complete")
    with (output/"episodes.csv").open(newline="") as file:
        episodes=list(csv.DictReader(file))
    start_by={(r.path_id,r.case_id,str(r.start_id)):r for r in scenarios}
    expected={(identity["study_id"],method,seed,*k) for method,seed,_ in policies for k in start_by}
    actual={key(r):r for r in episodes}
    check(len(actual)==len(episodes)==840 and set(actual)==expected,"expected exactly 840 paired episode keys")
    total=0
    seen=set()
    with gzip.open(output/"steps.jsonl.gz","rt", encoding="utf-8") as file:
        for k,raw in groupby((json.loads(line) for line in file),key):
            check(k in actual and k not in seen,(k,"unknown/repeated episode in raw steps"))
            seen.add(k)
            r=actual[k]
            scenario=start_by[k[3:]]
            fields=("m1_kg","m2_kg","b1_nm_s_rad","b2_nm_s_rad","mp_kg","offset1_deg","offset2_deg")
            check(all(near(r[field],value) for field,value in zip(fields,(*scenario.values,*scenario.offsets_deg))),
                  (k,"physical parameters"))
            design=json.loads(config.read_text())
            initial=[math.radians(a+b) for a,b in zip(design["reference"]["a_deg"],scenario.offsets_deg)]+[0.,0.]
            rows=list(raw)
            check(vector(rows[0]["state0_rad_rad_s"],initial), (k,"paired start"))
            recomputed=verify_episode(r,rows,identity)
            r.update(recomputed)
            r["complete"]=r["complete"]=="True"
            r["start_id"]=int(r["start_id"])
            total+=len(rows)
    check(seen==expected,"some episodes have no raw steps")
    with (output/"pairs.csv").open(newline="") as file:
        raw_pairs=list(csv.DictReader(file))
    rebuilt=pairs(list(actual.values()))
    check(len(raw_pairs)==len(rebuilt)==1440,"wrong comparison pair count")
    for original, new in zip(raw_pairs, rebuilt):
        for col,val in new.items():
            field=original[col]
            check((field=="" if val is None else (near(field,val) if col.startswith("delta_") else field==str(val))),
                  (col,"wrong pairing table"))
    return {"episodes":len(episodes),"decisions":total,"pairs":len(rebuilt),
            "completed":sum(r["complete"] for r in episodes)}
