# R54 replay

Archive paths relative to neon-work project base. Extract into a fresh copy. The frozen lock is included; do not generate or overwrite it. Use the same Linux CPU environment as R50 (NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49:$PWD/r50
python r54/r54.py run
python r54/audit.py
python r54/report.py
```

Audit replays physical state, independently reconstructs torque commands and causal estimator trajectory, reset-only mass transfer, data-based common held-out torque prediction, singular values, and recovery metrics. No true parameter is used in competitive control. No RL training or hardware experiment.

