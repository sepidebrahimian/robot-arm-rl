"""Verify final held-out data byte hashes, coverage and independent metrics."""
import argparse
import json
from pathlib import Path

from robot_arm_rl.final_verify import verify_files

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--suite",choices=["final"],required=True)
p.add_argument("--models",type=Path,default=Path("reports/models.json"))
p.add_argument("--config",type=Path,default=Path("configs/study.json"))
p.add_argument("--output",type=Path,default=Path("runs/direct-torque-v1/final"))
a=p.parse_args()
print(json.dumps(verify_files(a.output,a.config,a.models),sort_keys=True))
