Unpack the complete Drive evidence ZIP with relative folders intact. Use Linux Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Stable Baselines3 2.7.1, Torch 2.8.0 CPU, Matplotlib 3.10.8. From the unpack directory:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mpl"
export PYTHONPATH="$PWD/r24-src/src"
python r40/r40.py preflight --out r40/run
python r40/r40.py screen --out r40/run
python r40/audit.py
```
The screen reloads each selected actor using native TD3 inference. All its checkpoint choices depend only on tune runs; it reads held-out screen episodes once. The evaluation actor uses two normalized absolute actions, not the gravity warm-up behavior. A training repeat can use the locked inputs plus CPU environments in separate working directories (no existing `r40/run/{mode}-{seed}` dirs), invoking `python r40/r40.py train --out r40/run --mode zero --seed 40101` and the other five pairs, then screen. Numerical summaries and raw transition traces are the comparison target; archive ZIP/gzip metadata contains timestamps.
