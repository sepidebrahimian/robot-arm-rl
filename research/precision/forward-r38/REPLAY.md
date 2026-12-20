Unpack the Drive evidence ZIP with relative folders intact. Use Linux Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10.8. No checkpoints, extra sensor information, or training. From the unpack root:
```bash
export PYTHONPATH="$PWD/r24-src/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python r38/r38.py screen --out r38/run
python r38/audit.py screen
```
The launcher checks the R37 dependency lock and R38 code, protocol and inputs. Reruns may differ in gzip wrapper timestamps; compare raw decompressed lines or metrics. Confirmation is an independently locked split; the CLI refuses to run it unless the screen summary passed. The manual preflight checked 400 identical nominal/adaptive decisions against native R37 on a separate fixture. The raw audit recalculates both predictors on every gate window, its timing, exact tape, causal estimates, torque efforts and RMSEs.
