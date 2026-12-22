# R86 | Load-estimator reset and virtual predictor filter

This simulated study holds the controller gains and actuator queue fixed.
Its four factorial arms switch two components independently: a strictly
causal reset of the load estimator's accumulated statistics, and an 80 ms
filter used **only** by the virtual forward predictor. The fifth, privileged
parameter arm is descriptive, not a candidate. The scripts do not train a
policy, run a hardware controller, or initiate a later study.

- [`controller86.py`](controller86.py): control and exact command-replay logic.
- [`analysis86.py`](analysis86.py): paired attribution and separate guard rules.
- [`run_r86.py`](run_r86.py): original frozen simulation and audit entry point.
- [`report86.py`](report86.py): figure and archive tooling for previously audited data.
- [`requirements-lock.txt`](requirements-lock.txt): pinned Linux x86-64 CPU environment.
- [`SOURCE-SHA256.json`](SOURCE-SHA256.json): exact tracked-source hashes.

The Git snapshot does **not** contain the experiment protocol, case banks,
fits, receipt records, raw routes, model artifacts, or reports. It does not
fabricate substitutes for them. The original controller and launcher bytes
are not patched here. The private replay folders stay outside the clone.
The [R74–R85 source index](../replay-r74-r85/README.md) covers the earlier
methods and shows the corresponding checked R82 launcher.

## Verify the Git source only

From this repository root, no project installation is required:

```bash
D=research/precision/forward-r86
python3 "$D/prepare_replay.py" --check-source
```

## Restore exact replay inputs and smoke-check the original entry point

Use Linux x86-64, Python 3.12.16 and the CPU wheel. Place only your
owner-authorized original packages, with unchanged names, in a local directory:

| File | Why it is needed |
| --- | --- |
| `R86-results-and-replay.zip` | Exact R86 protocol, pinned inherited runtime, test lock and fit evidence. |
| `R82-execution-edge-v3.zip` | Checked import/fixture adapters and exact historical compatibility packages. |
| `R85-complete-audited.zip` | Original previous-stage integrity anchor, original fixture bundle and case evidence. |

The restore job checks each original SHA-256 before extraction and requires a
new destination directory outside Git. Its `--smoke` check imports the
original checked R82 alias inside the restored R86 runtime, verifies the
original source and existing locks, and runs the R86 `--help` entry. It does
not launch a simulation, fit a model, open a new test, or rescore results.

```bash
D=research/precision/forward-r86
python3.12 -m venv .venv-r86
. .venv-r86/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m pip install -r "$D/requirements-lock.txt"
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r86" --smoke
```

For an authorized **audit of existing records**, add the two original
`R86-raw-routes-00-to-05.zip` and `R86-raw-routes-06-to-11.zip`
to your local archives, and stage with `--raw-audit` in a new directory.
This restores the existing route shards and deliberately does not install
the archived summary output, so the original `r86/run_r86.py audit` can
recompute a separate audit from saved commands without integrating a new
trajectory. Do not rerun already-completed scored blocks or generate new
locks for this audit.

راهنمای کوتاه: بررسی سورس به بستهٔ خصوصی نیاز ندارد. برای بازپخش دقیق
R86، سه بستهٔ اصلی را بدون تغییر نام جداگانه تهیه کنید. دستور بالا
صحت ورودی‌ها و فایل راه‌انداز را می‌سنجد و آزمایش تازه‌ای اجرا نمی‌کند.
