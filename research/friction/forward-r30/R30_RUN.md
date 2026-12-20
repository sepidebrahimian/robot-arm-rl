# R30 resume or reproduce
Use R23 fixed source in sibling forward-r23, R23 dependencies and R23_REPO pointing to the project. Preserve freeze.json and the two case-file SHA-256 values; no host setup or RL checkpoint is required beyond research code and existing environment. Freeze additionally checked R21–R23/R25/R26/R28/R29 case tables archived separately.
```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python r30.py screen validation periodic
python r30.py screen validation harmonic
python finish.py select
# Run only if selection-lock.json contains a non-null selected method:
python r30.py screen confirmation periodic
python r30.py screen confirmation harmonic
python finish.py report
```
For a completed route preserve the existing trace/metrics; rerun only a missing/incomplete route with the exact archived cases. There is no model training or tuning on confirmation.
