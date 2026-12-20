# R44 evidence / reproducibility

This bundle is an isolated simulation diagnostic. Nothing in main is modified. It contains the frozen set of scenarios, seeds, conditions, arm choices and exact source/config file hashes, the raw data, validating outputs and accompanying scripts. No scientific inference is made under a claim that the P5ridge controller was tuned or tested on external hardware.

Original layout from a clean archive (load the same native dependencies as R42 using the local CPU venv; tools here additionally use Matplotlib 3.10):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42
python r44_payload/r44.py
python r44_payload/audit.py
```

The first command requires the preserved `r44_payload/run/lock.json` and verifies it before any action. Work in a copy because output files (but not the lock) are regenerated. The pinned source/config tree is included. To reproduce the lock alone, copy the supplied full original directory, remove `run/lock.json` from the copy only, and use `--freeze-only`. `verification.json` counts raw commands, failures, and completed episodes directly and cross-checks each case, endpoint, torque, RMSE, estimation trace, and effort against recomputed quantities. Closure is simulation-only. Archive includes fixed native references to independently verify the matched experiment; training not included.

