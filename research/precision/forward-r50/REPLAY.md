# Replay and audit R50
Extract in a fresh scratch directory retaining r50, r49, r42/pinned and r44a-restored as siblings. r49/r49.py is the original exact full-history implementation used as reference, R44A supplies P5_active, and native dynamics/configuration are under r42/pinned. The archive has experiment code, raw traces, summaries and figures. No GitHub writes, model weights, hardware or contact model are required.

Requirements: Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10.x.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r44a-restored:$PWD/r49:$PWD/r50
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p "$MPLCONFIGDIR"
# Recheck archived trajectories:
python r50/audit.py
# Or in an isolated copy regenerate:
mv r50/run r50/run-archived
python r50/r50.py freeze
cmp r50/run/lock.json r50/run-archived/lock.json
python r50/r50.py run
python r50/audit.py
```
