Unpack the Drive evidence ZIP with relative folders intact. Use Linux Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10.8. No training checkpoints, future sensor information, or oracle input. From the unpack root:
```bash
export PYTHONPATH="$PWD/r24-src/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python r39/r39.py preflight --out r39/run
python r39/r39.py screen --out r39/run
python r39/audit.py
```
The launcher checks locked R37/R38 dependencies, R39 protocol, cases and routes. Rerunning the raw gzip may change header timestamps; compare raw decompressed lines or scientific outputs. The embedded R38 confirmation case metadata is not executed. The protocol is a mechanistic 2×2 diagnostic, not model selection.
