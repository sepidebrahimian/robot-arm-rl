R37 replay: unpack into an isolated folder preserving r37/ and r24-src/. Use Python 3.12.16 with NumPy 2.3.5, Gymnasium 1.2.1, Stable Baselines3 2.7.1, Torch 2.8 CPU (the last two are imported only by the independent R31 audit), Matplotlib 3.10.8 (figure). No checkpoints or network access needed. From the unpack root:
```bash
export PYTHONPATH="$PWD/r24-src/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python r37/r37.py screen --out r37/run
python r37/audit.py
```
The raw gzip header may change with the clock; compare decompressed contents or numeric summaries. Replay verifies locked study code and input files before executing. The freeze action is intentionally not needed to replay; it additionally requires the older case archives for overlap verification. The GitHub research commit contains the technical snapshot; the verified Drive evidence ZIP contains all pinned replay files and full trajectories. None of the privileged methods is suitable for real control or uses RL.
