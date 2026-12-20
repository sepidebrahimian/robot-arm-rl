# R64 replay

Archive paths relative to neon-work project base. Extract code/results and six raw part archives into the same empty destination to recover the exact tree. Check every manifest. The frozen lock is included; do not generate or overwrite it. Use the same Linux CPU environment as R60 (NumPy 2.3.5, Gymnasium 1.2.1, Stable Baselines 3 2.7.1, Torch 2.8 CPU, Matplotlib 3.10):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49:$PWD/r50:$PWD/r54:$PWD/r55:$PWD/r56:$PWD/r57:$PWD/r58:$PWD/r59:$PWD/r60
python r64/r64.py run
python r64/audit.py
python r64/analyze.py
python r64/report.py
```

All files re-generated except the frozen lock. The default audit spot checks deterministic RK4 sample indices, all observed failures, independent arm commands, observer step alignment, frozen actor outputs, and every raw metric. Add `--full` to audit every recorded RK4 transition, which takes longer. Replay uses only the five verified saved checkpoints. No new training.

