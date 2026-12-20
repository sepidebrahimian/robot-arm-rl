# Replay and audit R49

Extract in a fresh scratch directory, retaining r49, r42/pinned and r44a-restored as siblings. r42 includes the pinned native simulator and r44a-restored includes the original P5_active estimator and both helpers. Each arm uses frozen calibration or the same causal estimator; only the declared memory rule differs. No external weights, Gym wrappers, or hardware are needed.

Requirements: Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10.x.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r44a-restored:$PWD/r49
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p "$MPLCONFIGDIR"
# Recheck archived trajectories:
python r49/audit.py
# Or in an isolated copy, regenerate:
mv r49/run r49/run-archived
python r49/r49.py freeze
cmp r49/run/lock.json r49/run-archived/lock.json
python r49/r49.py run
python r49/audit.py
```

The controller is not told true payload, switch flag or clock. Only the simulator's plant parameter mutates, with continuous physical states and no impact modeling. All validation clocks are for paired measurement, not control input.
