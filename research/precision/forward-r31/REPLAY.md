# R31 reproduction
Unzip into a scratch directory with these paths. Bundled r24-src files are frozen from 3594f205d346408dbb2e74d3175a5fd0521c58da. No external service, trained input policy, or special hardware is needed. Use Linux x86_64 CPU and the existing Python 3.12.16 environment with versions in `run/freeze.json`; exact supporting package versions are in `packages.txt`. Do not replace project `requirements-lock.txt` or change the project's public runs. Use absolute paths.

```bash
top="$PWD"; py="/absolute/path/to/venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$top/r31/.mpl" PYTHONPATH="$top/r24-src/src"
"$py" r31/preflight.py "$top/r24-src/configs/study.json"
"$py" r31/r31.py freeze --config "$top/r24-src/configs/study.json" --out "$top/r31/reproduction"
cmp r31/run/freeze.json r31/reproduction/freeze.json
bash r31/launch.sh "$py" "$top/r24-src" "$top/r31/reproduction"
```

The launcher runs at most two one-thread workers concurrently; use sequential individual `train` commands on a smaller machine. Run all selections before seeing the holdout. To recover interrupted training, verify workers have exited, set aside **only** the incomplete seed's subfolder, then rerun the same `train --seed <seed> --config <abs> --out <abs>` line, not with a new seed. Existing completed seed directories are never overwritten by train. If screening was interrupted, first verify all `lock.json` files and move incomplete screen traces aside, then rerun `screen`. The research checkpoints are for this simulated wrapper, not the native full-torque controller.

Check paired raw outputs and plots with `python r31/audit_plot.py` against the archived `r31/run`; for an alternate fresh replay, copy script beside that run or rename run locally. Zero/nominal use no checkpoint.
