# R65 replay

Paths relative to the neon-work project base. Extract code/results and both raw parts into the same empty destination. Check all manifests. The frozen lock is included; do not generate or overwrite it. Same Linux CPU environment as R60 (NumPy 2.3.5, Gymnasium 1.2.1, Stable Baselines 3 2.7.1, Torch 2.8 CPU, Matplotlib 3.10):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49:$PWD/r50:$PWD/r54:$PWD/r55:$PWD/r56:$PWD/r57:$PWD/r58:$PWD/r59:$PWD/r60
python r65/r65.py run
python r65/audit.py --full
python r65/analyze.py
python r65/report.py
```

All files re-generated except the frozen lock. Audit independently checks the DOB integral using native momentum + an independent analytic derivative, the shared residual and absolute torques, raw receipt alignment, frozen actor outputs, every raw metric and all RK4 transitions when run with --full (as in the saved verification). Replay uses the original five checkpoint weights only. No new training.

