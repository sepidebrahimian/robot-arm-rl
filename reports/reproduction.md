# Reproduction record

The original experiment was run on Linux x86-64 CPU with Python 3.12.16,
NumPy 2.2.6, Gymnasium 1.2.1, Stable-Baselines3 2.7.1, PyTorch 2.8.0+cpu
and Matplotlib 3.10.7. See the [package lock](../requirements-lock.txt)
and [frozen study design](../configs/study.json). RL inference and
numerical-library worker counts were constrained to one.

## Clean checkout audit

The S11 audit used a separate fresh Git clone of
`d5fdb376bdac7a4f7090c0293f4d8f17ec3cc872`, a separately created
virtual environment, the [README installation](../README.md), and a
different output directory. In order:

```bash
python -m pip check
python -m pytest -q
python -m robot_arm_rl --config configs/study.json
python scripts/build_cases.py --verify
python scripts/check_geometry.py
python scripts/check_physics.py
python scripts/run_baseline.py
python scripts/check_env_step.py
python -m robot_arm_rl.evaluate --suite final --output runs/rebuilt/final
python scripts/verify_results.py --suite final --output runs/rebuilt/final
python -m robot_arm_rl.plots --suite final --input runs/rebuilt/final --output runs/rebuilt/analysis
python scripts/compare_reproduction.py reports/final runs/rebuilt/final
```

Early diagnostic scripts regenerate some checked-in plots/tables; run in
a separate clean clone to preserve any local edits. No virtual environment,
unpublished training file or privately supplied document is needed to
replay the six selected policies. Both full training groups are separable
from reproduction. No training was run as part of this audit.

The clean clone passed all 62 tests. Coordinates across the four
geometry checks differed from the references by at most 1.11e-16 m, the
physics checks reproduced the potential/energy and friction behavior,
and the classical and single-decision Gymnasium/SB3 checks completed.
All six archived model hashes matched. The reproduction used the same
840 planned keys and rebuilt 168,000 decisions and 1,440 comparison
rows. The maximum difference over compared numeric episode fields was
0.0 on this CPU and package set (predeclared tolerances 1e-5 relative,
1e-6 absolute); end reasons and time matched. Four analysis tables,
eight SVG files and pixels of eight PNG files matched.
[Machine-readable comparison](analysis/reproduction-check.json).

Full independent training seeds took about 15–17 minutes each in this
environment. The original held-out evaluation is on the order of six
minutes on the same host; performance is machine-dependent. The
full trace is about 40 MiB in the supplementary archive. The selected
models needed for Git-only replay are [included in this checkout](models.json).
See [per-file hashes and sizes](final/manifest.json) for the original
evaluation outputs. No external service beyond dependency installation
and GitHub was used in the clean evaluation/install path.

To check the supplementary raw archive, extract it into a fresh output
directory, then invoke `scripts/verify_results.py` with that directory
as `--output`. Its gzip bytes can differ from an independent
replay's because headers/metadata identify distinct executions.
