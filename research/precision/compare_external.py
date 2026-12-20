"""Exploratory cross-probe of direct actor checkpoints; no training or selection."""
import argparse, hashlib
from pathlib import Path
import numpy as np
import torch
from pilot import ROOT, atomic, apply, freeze, roll
from robot_arm_rl.scenarios import read_scenarios
from stable_baselines3 import DDPG
p=argparse.ArgumentParser()
p.add_argument("models",type=Path)
p.add_argument("--out",type=Path,default=ROOT/"teacher-cross-probe.json")
args=p.parse_args()
names=[f"{method}-{seed}" for method in ("teacher_actor","cold_ddpg","warm_ddpg") for seed in (11,22)]
paths={name:args.models/f"{name}.zip" for name in names}
if not all(v.is_file() for v in paths.values()):
 raise RuntimeError("wait for all six completed artifacts")
torch.set_num_threads(1)
freeze()
rows=read_scenarios(ROOT/"screen.csv")
base=roll(None,rows)
all_results={}
for m,path in paths.items():
 r=roll(apply(DDPG.load(path,device="cpu")),rows)
 matched=[(x["joint_score_deg"],y["joint_score_deg"]) for x,y in zip(r,base) if x["complete"] and y["complete"]]
 score={ "completed":sum(x["complete"] for x in r), "attempted":len(r), "paired_mean":None,"classical_on_paired":None,
          "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"rows":r}
 if matched:
  a,b=np.mean(matched,axis=0)
  score.update(paired_mean=float(a),classical_on_paired=float(b),improvement_pct=float(100*(1-a/b)))
 all_results[m]=score
 print(m,{k:v for k,v in score.items() if k not in ("rows","sha256")},flush=True)
atomic(args.out,{"classical":base,"models":all_results,
 "warning":"Development cross-probe; later idea ranking uses these scenarios, so not confirmation."})
