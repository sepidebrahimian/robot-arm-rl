# Replay R62
Extract R62-frozen.zip, R62-results.zip, R62-raw-*.zip and all R62-checkpoints-*.zip at the same workspace root, creating sibling r42/r44a-restored/r49…r62. Hardware not claimed. Use Python 3.12.16 with torch 2.8 CPU, Gymnasium and stable-baselines3 matching the 2R bench. From r62/:
```bash
export P=../env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$PWD/../r42/pinned/src:$(printf '%s:' "$PWD"/../r{42,44a-restored,49,50,54,55,56,57,58,59,60})
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p .mpl
"$P" audit.py
```
For simulation replay only make an isolated copy and run `"$P" r62.py screen --part N` for N=0…7; this reloads archived selected weights. To retrain delete only the intended training branch directory in a separate copy and run `"$P" r62.py train --seed 62101 --arm blind` or the explicit alterblind. For the other files use the seed schedule in the protocol. Save all new log outputs separately. Training may not bit-match on other systems. The audit independently verifies received-torque indices, extrapolation, estimated/true inertia as diagnostic only, saturation/headroom, event times, completion, raw errors/effort and checkpoint selection.
