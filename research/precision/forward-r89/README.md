# R89 | Does a stronger fixed gain preset change the reset benefit?

This simulation compares two preregistered feedback and disturbance-observer
gain presets with the same four causal filter/reset variants. The controller
logic, plant, and native measurement interface are unchanged. This is a
sensitivity comparison, not gain tuning, training, or controller promotion.

- [`plant89.py`](plant89.py): exact fixed gain preset overlay.
- [`run_r89.py`](run_r89.py): original experiment and offline audit driver.
- [`analysis89.py`](analysis89.py): paired gain/reset contrasts and guard ledgers.
- [`SOURCE-SHA256.json`](SOURCE-SHA256.json): exact archived public source digests.

The sealed-bank generator and its literal seeds, cases, fits, raw trajectories,
and reports remain private.

## Check the public source

```bash
D=research/precision/forward-r89
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact replay tree

Use the [R86 Linux CPU environment](../forward-r86/README.md) with Python
3.12.16 and the same dependency lock. Download the original owner-authorized
archives into one local directory with their original names:

| Archive | Role in restore |
| --- | --- |
| `R89-results-and-replay.zip` | R89 frozen inputs, fixture qualification and test/fit locks. |
| `R88-results-and-replay.zip` | Exact predecessor sensor and checked lineage. |
| `R87-results-and-replay.zip` | Exact prior experiment and its pinned archive checks. |
| `R86-results-and-replay.zip` | Exact controller and historical runtime. |
| `R82-execution-edge-v3.zip` | Original checked historical launcher and fixture compatibility. |
| `R85-complete-audited.zip` | R86's historical integrity anchor. |

```bash
D=research/precision/forward-r89
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r89" --smoke
```

The destination must be new and outside Git. `--smoke` loads the original
launcher and checks predecessor hashes and archived fixture/test/fit locks.
It does not run or score a trial. A Git-only clone is not an exact replay.

To stage already recorded evidence, put the original
`R89-durable-archive-manifest.json` beside the compact archives and the 12
`R89-test-block-*.zip` files in a `raw-routes/` subdirectory. Add
`--raw-audit` to the restore command in a new directory; each block is size-
and SHA-256-checked. To rederive summaries from those existing records, enter
the restored directory and run `python r89/run_r89.py audit --workers N`.
That audit uses the archived locks, fits and blocks without generating a new
trial bank. R89 outcome files are not installed during the restore.

راهنمای کوتاه: بررسی سورس به آرشیو نیاز ندارد. برای بازپخش، بسته‌های اصلی را
کنار هم بگذارید. دستور `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
