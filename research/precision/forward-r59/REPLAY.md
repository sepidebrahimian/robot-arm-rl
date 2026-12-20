# R59 replay

Archive paths relative to neon-work project base. Extract into a fresh copy. The frozen lock is included; do not generate or overwrite it. Use the same Linux CPU environment as R58 (NumPy 2.3.5, Gymnasium 1.2.1, Stable Baselines 3 2.7.1, Torch 2.8 CPU, Matplotlib 3.10):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49:$PWD/r50:$PWD/r54:$PWD/r55:$PWD/r56:$PWD/r57:$PWD/r58
python r59/r59.py run
python r59/audit.py
python r59/report.py
```

Audit replays physical state, independently reconstructs torque commands and causal estimator trajectory, measurement receipt-index alignment and past-torque current state extrapolation. Hardware delay modeling and learned correction under delay are not part of this test.

