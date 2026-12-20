# Replay R61
Extract R61-frozen.zip, R61-results.zip, R61-raw-*.zip and all R61-checkpoints-*.zip at the same workspace root, creating sibling r42/r44a-restored/r49…r61. Hardware not claimed. Use Python 3.12.16 with torch 2.8 CPU, Gymnasium and stable-baselines3 matching the 2R bench. From r61/:
```bash
export P=../env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$PWD/../r42/pinned/src:$(printf '%s:' "$PWD"/../r{42,44a-restored,49,50,54,55,56,57,58,59,60})
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p .mpl
"$P" audit.py
```
For simulation replay only make an isolated copy and run `"$P" r61.py screen --part N` for N=0…7; this reloads archived selected weights. To retrain delete only the intended training branch directory in a separate copy and run `"$P" r61.py train --seed 61101 --arm native` or the explicit alternative. For the other files use the seed schedule in the protocol. Save all new log outputs separately. Training may not bit-match on other systems. The audit independently verifies received-torque indices, extrapolation, estimated/true inertia as diagnostic only, saturation/headroom, event times, completion, raw errors/effort and checkpoint selection.
