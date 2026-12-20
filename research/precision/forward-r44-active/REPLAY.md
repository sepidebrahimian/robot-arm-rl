# Reproduce R44A / Neon phase 1

Use a fresh scratch copy of this archive. File paths in the ZIP are relative to the experiment root and include the actual pinned native package/config. No GitHub writes, hardware, plotting inputs from other projects, or model weights are required. The original R44 evidence ZIP remains a separate already verified artifact; it is required as input only to cross-check the replay against the archived original traces.

Install Python 3.12.16 with NumPy 2.3.5, Gymnasium 1.2.1, and Matplotlib 3.10.x. From the extracted directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$PWD/repo/src:$PWD
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p "$MPLCONFIGDIR"
# The runner requires an empty output path. Work on a copy, not the archived output.
mv primary primary-archived
python active.py primary
python audit.py --archive-r44 /path/to/original/R44-evidence.zip
```

Holding the lower payload bound followed by clipping the other four components is intentionally not a box-constrained solve. No symmetric-regularization run was needed in this phase: the base active-set intervention passed the target and pure-friction conditions without stronger regularization. Original R44 files and results remain unchanged.
