Unpack the private Drive evidence ZIP with relative folders intact. Use Linux Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Stable Baselines3 2.7.1 and Torch 2.8.0 CPU. From the unpack root:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mpl"
export PYTHONPATH="$PWD/r42/pinned/src"
python r42/run_map.py preflight --out r42/run
python r42/run_map.py screen --out r42/run
# If the pinned screen finishes saving its episodes but raises an int64 JSON error:
python r42/summarize_saved.py
python r42/audit.py
```
The R42 screen loads frozen actors, never retrains or chooses a new best checkpoint. It checks all locked source, model and case hashes. Numeric and decompressed trace checks are the comparison target; archived gzip metadata can contain timestamps. Adaptive comparator is the unchanged R14 code and does not receive actual payload values. The R41 audit is separate and reads the confirmed four S09 raw archives plus the main 840-case episode table; it did not produce new trajectories.
