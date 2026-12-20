# R22 reproducibility / precise resume
Use the research branch R21 version with the preregistered source hash. The archive expects sibling output/source folders forward-r18, forward-r19, forward-r20, forward-r21, and forward-r22. R18/r21 source and frozen hashes are needed, but no learned model/checkpoint is loaded. R19/R20/R21 old case tables are needed only to verify new scenario freeze; use the already frozen R22 scenario table and SHA-256 if recreating archive.
```bash
export R18_REPO=/absolute/path/to/robot-arm-rl
export PYTHONPATH="$R18_REPO/src"
python r22.py screen slow-holdout
python r22.py screen multi-holdout
python finish.py
```
If interrupted, rerun only a missing/incomplete route with the exact archived code and cases, not a resampled route. A completed route means its .json exists with 486 outcome rows and its .csv.gz passes the finish audit. Earlier verified files stay intact. The optional concurrent runner does both routes and then independent metric/torque checks. No gains or estimator are fitted, and no new reinforcement learning is run.
