# R24 reproducibility

This standalone diagnostic was verified with Python 3.12.16, NumPy 2.3.5, and Matplotlib 3.10.8. Use a separate environment for these versions; do not change the pinned thesis environment. No RL dependencies are needed for this specific diagnostic. Use the exact native dynamics/config from commit `3594f205d346408dbb2e74d3175a5fd0521c58da` (unchanged in this commit). The source code and published summaries are versioned; fresh outputs should be written outside the repo.

From the repository root, with the working directory on this commit:

```bash
export PYTHONPATH="$PWD/src"
export MPLCONFIGDIR=/tmp/r24-mpl
export OPENBLAS_NUM_THREADS=1
OUT=/tmp/r24-evidence   # must not already exist
python research/friction/forward-r24/r24.py --config configs/study.json --out "$OUT"
python research/friction/forward-r24/plot_verify.py "$OUT"
python research/friction/forward-r24/mass_mismatch.py --config configs/study.json --run "$OUT"
```

The pilot tests a condition-number selection criterion under a constrained random candidate budget. It is not a reproduction of the primary source's experimental effect size, nor an online controller or a tested robotic hardware implementation. Median paired changes rounded to zero, with five selected trajectories changing. See the [source paper](https://arxiv.org/abs/2409.05054v2) and the raw summaries in this directory.
