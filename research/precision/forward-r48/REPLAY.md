# R48 reconstruction and replay

Extract the archive into a fresh scratch directory. It preserves three sibling paths: r48 (study), r42/pinned (native CPU simulator), and r44a-restored (original verified P5_active estimator and its helper). Do not alter the raw evidence; run the replay only in a copy. Source lock SHA must agree with the archived run/lock.json. Hardware was not used.

Requirements: Python 3.12.16, NumPy 2.3.5, Gymnasium 1.2.1, Matplotlib 3.10.x. From the extracted root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r44a-restored:$PWD/r48
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p "$MPLCONFIGDIR"
# Readback audit:
python r48/audit.py
# To rerun identically, move the archived run first, then regenerate the same lock:
mv r48/run r48/run-archived
python r48/r48.py freeze
cmp r48/run/lock.json r48/run-archived/lock.json
python r48/r48.py run
python r48/audit.py
```

The optional Persian explanatory paragraph added to the delivered report discusses the computed-torque feedback inertia. It is not a new experiment or a change to the locked outcomes.
