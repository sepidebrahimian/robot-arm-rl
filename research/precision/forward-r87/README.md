# R87 | Is a load-estimator reset specific to a change in payload?

This simulation holds the four causal R86 controllers, their gains and their
actuator queue fixed. It compares a payload step, a payload ramp, a brief
post-motor torque pulse that does **not** change payload, and a matched sham.
The point is to distinguish a useful response to a load change from a false
reset induced by a different disturbance. No policy is trained or promoted.

- [`run_r87.py`](run_r87.py): original experiment and offline audit driver.
- [`plant87.py`](plant87.py): factors, simulator overlay and replay checks.
- [`analysis87.py`](analysis87.py): paired attribution and specificity metrics.
- [`run_checked_r87.py`](run_checked_r87.py): original separate execution edge.
  It changes an archive JSON writer to preserve NumPy integer counts as exact
  Python integers. It does not change policy, system dynamics or objectives.
- [`SOURCE-SHA256.json`](SOURCE-SHA256.json): exact archived bytes for the
  public source files. The deterministic sealed-bank generator and its seed
  values, case records, fits, raw trajectories, receipts and reports are not
  published. The owner-authorized archives retain them unchanged.

## Verify the Git source only

```bash
D=research/precision/forward-r87
python3 "$D/prepare_replay.py" --check-source
```

## Restore an exact replay tree

Use the [R86 Linux CPU environment](../forward-r86/README.md) with Python
3.12.16 and the same dependency lock. Keep these owner-authorized archives
with their original names in one local directory:

| File | Contents required by this restore |
| --- | --- |
| `R87-results-and-replay.zip` | Exact protocol and sources, serialization edge, qualified fixture, and existing lock/fit records. |
| `R86-results-and-replay.zip` | Exact predecessor audit and summary required by R87 and its pinned inherited runtime. |
| `R82-execution-edge-v3.zip` | Original checked historical launch and fixture compatibility. |
| `R85-complete-audited.zip` | Historical integrity anchor required by the R86 runtime. |

```bash
D=research/precision/forward-r87
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r87" --smoke
```

A SHA-256 mismatch stops the restore; the destination must be a new directory
outside Git. `--smoke` loads the verified `r87/run_checked_r87.py --help` and
checks the original sources, R86 evidence and R87 fixture/test/fit locks.
This does not run or score a trial. A Git-only clone is not sufficient for an
exact replay.

For an authorized audit of existing evidence, add `--raw-audit` to the restore
command in a new directory. Provide either both unchanged grouped archives
(`R87-raw-routes-00-to-05.zip`, `R87-raw-routes-06-to-11.zip`), or the original
`R87-durable-archive-manifest.json` beside the compact archives and the 12
`R87-test-block-*.zip` files in a `raw-routes/` subdirectory. The individual
files are each under 10 MB. The restore verifies their identities and only
stages the already recorded blocks. To independently rederive the audit from these
records, run `python r87/run_checked_r87.py audit --workers N` from that staged
workspace. Do not generate a replacement fixture, bank, fit or lock for an
archive audit. Original R87 summary files are intentionally not installed so
that the audit can write separate outputs.

راهنمای کوتاه: بررسی سورس به بستهٔ آرشیوی نیاز ندارد. بازپخش دقیق R87 به
بسته‌های اصلی نیاز دارد. دستور `--smoke` فقط صحت فایل‌ها و راه‌انداز را
می‌سنجد؛ آزمایش تازه‌ای اجرا نمی‌کند.
