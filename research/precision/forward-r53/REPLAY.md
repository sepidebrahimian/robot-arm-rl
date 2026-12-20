# R53 replay

The archive paths are relative to the neon-work project base. Extract into a fresh copy. The frozen lock is included; do not generate or overwrite it. Use the same Linux CPU environment as R52 (NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10 for plotting):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49:$PWD/r52
python r53/r53.py run
python r53/audit.py
python r53/report.py
```

Audit replays physical state, independently reconstructs torque commands, common estimator history SHA, selected arm truth mask and efficacy metrics including sustained final and band occupation. All post-fork arms are privileged witnesses; none estimates the supplied true tip. No RL training or hardware experiment.

