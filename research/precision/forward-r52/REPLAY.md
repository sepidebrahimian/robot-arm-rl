# R52 replay

Use the original Linux CPU environment for native R49 with numpy 2.3.5 and gymnasium 1.2.1 (matplotlib for plotting). Archive paths are relative to the neon-work project base. Extract into a fresh copy. The initial frozen lock is included; do not overwrite it. Raw outputs can be regenerated:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49
python r52/r52.py run
python r52/audit.py
python r52/report.py
```

The audit reconstructs the common estimator-state SHA from its causal history independently of the runner, checks the 5 exact copied starts, independently reconstructs torque commands and physical states, and recomputes outcomes. Truth is supplied to specifically labelled branch witnesses only. This experiment is a simulation diagnostic, not model training, hardware deployment, or a proposed control law.

