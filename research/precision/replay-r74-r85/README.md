# Research-branch replay sources: R74–R85

This snapshot adds the project-authored experimental methods beyond R73. It is
separate from the original study on `main`. No raw traces, private archive links,
unpublished reports, holdout case banks, credentials or model binaries are in
this source directory. The working simulators remain numerical, not hardware.

## Find a stage

| Stage | Source and entry point |
| --- | --- |
| [R74](work/r74) / [R75A](work/r75a) | `r74.py` / `r75a.py`: causal friction-detection calibration replays. |
| [R76A](work/r76a) / [R76B](work/r76b) | `r76a.py` / `r76b.py`: observation bounds and smooth map studies. |
| [R77A](work/r77a), [R77B](work/r77b), [R77C](work/r77c) | `experiment.py` in each folder: limited corrections, utility gate and transfer. R77C has a separate trace-only compatibility file. |
| [R78A](work/r78a), [R78B](work/r78b) | `run_r78a.py` / `run_r78b.py`: added passive friction / dead zone. |
| [R79](work/r79) / [R80](work/r80) | `run_r79.py` / `run_r80.py`: fixed actuator lag and a matched factorial study. The R79 audit has a separate exact-clock adapter. |
| [R81](work/r81) | `run_r81.py`: attribution with tuned and matched non-learning comparators. |
| [R82](work/r82) | **`run_checked_v3.py`**: packet delay and context headroom. It validates the original freeze and each of the separate execution/QA compatibility files. |
| [R83](work/r83) | **`run_checked_r83_v2.py`**: shadow prediction conditioned on the exact archived prefix; no experimental actuation. |
| [R84](work/r84) | **`run_checked_r84.py`**: known-delay closed-loop test and metadata-only QA adapter. |
| [R85](work/r85) | **`run_r85.py`**: fixed filter only in the virtual predictor; `finalize85.py` is the audit and report entry point. |

The real R82 runtime alias is [`launch_r82.py`](work/r82/launch_r82.py).
It binds the original checked R50 estimator used by R65; it is **not** a
placeholder. R83 imports it, as do the descendant controllers. The later
R82 overlays restore original R79 hooks and normalize cold-start origin labels
in the parity audit without changing the estimator, model or scientific
metrics. The three original overlay ZIPs are still required by the checked
runner; the restore command below recovers them from the exact complete package.

[Source manifest](SOURCE-MANIFEST.json) identifies the original archive member
and SHA-256 of every tracked historical text file. Frozen source bytes are
kept intact, alongside the recorded repair/QA files and separate helper scripts.

## Verify the source snapshot

From the repository root on Linux x86-64, CPU-only, with Python 3.12.16
(the [main README](../../../README.md#install-on-linux-x86-64-cpu-only) explains
how to obtain that version also on WSL):

```bash
D=research/precision/replay-r74-r85
python3.12 -m venv .venv-replay
. .venv-replay/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m pip install -r "$D/work/r82/requirements.txt"
python "$D/restore_replay.py" --check-source
python "$D/smoke_replay.py"
```

This checks exact source hashes, Python parsing and six packet queue algebra
fixtures. It does not rerun training or published simulation cases.

## Check the archived runtime entry points

A GitHub clone is **not** a complete experiment archive. To verify R82–R85
on the archived inputs, put your authorized originals
`R82-complete-audited.zip` through `R85-complete-audited.zip` in one local
folder, keeping their names. The staging tool checks each pinned archive
hash, restores the dependency tree into a **new** directory outside the
snapshot, and leaves original packages and Git unchanged.

```bash
python "$D/restore_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r85"
python "$D/smoke_replay.py" --workspace "$HOME/robot-arm-replay-r85"
```

Use `--through 82`, `83` or `84` when you only need that far.
`--include-raw` stages already archived route blocks for a raw-data audit;
it never runs a new score. The four-entry smoke requires the full R85 tree.
The historical stage [R82](work/r82/REPLAY.md), [R83](work/r83/REPLAY.md),
[R84](work/r84/REPLAY.md) and [R85](work/r85/REPLAY.md) guides describe the study
sequence; use the checked wrapper named above for any R82–R84 command.
Do not start a later phase from the historical syntax if its archived gate
did not qualify. Independent R84/R85 tests were not opened.

For R74/R75A, put the original calibration-only contract under
`r74/input/contract.zip` in an isolated workspace. R75A reads the
archived R74 selection and GLS feature files from the sibling `r74`.
For R76–R81, the archived protocols and replay guides document their separate
baseline archives, policy weights and immutable locks. Those inputs are not
substituted by arbitrary weights or new cases. R76 training instructions are
historical; this update does not rerun training.

راهنمای کوتاه: در شاخهٔ پژوهش، کد هر آزمایش در پوشهٔ خودش است. برای
اجرای دقیق، بسته‌های اصلیِ بالا را جداگانه و بدون تغییر نام تهیه کنید؛
فایل‌های خام، مدل‌ها و بانک آزمون در گیت‌هاب منتشر نشده‌اند.

