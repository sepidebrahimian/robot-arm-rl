# R88 | Sensitivity to an encoder-derived velocity signal

This simulation changes the observation channel, not the four frozen R86
controllers or the physical arm. It compares native direct observation,
12-bit angle quantization with direct velocity, and the same quantized angle
with a causal filtered backward difference for velocity. Calibration is shared
from the native channel; this is an inference-only stress comparison. The
encoder model is a generic simulation assumption, not a hardware specification.

- [`sensor88.py`](sensor88.py): the three causal observation interfaces.
- [`run_r88.py`](run_r88.py): original experiment and offline audit driver.
- [`analysis88.py`](analysis88.py): matched comparisons and guard ledgers.
- [`SOURCE-SHA256.json`](SOURCE-SHA256.json): exact archived public source digests.

The deterministic sealed-bank generator and its literal seeds, cases, fits,
raw traces and reports are private and are not in Git.

## Check the public source

```bash
D=research/precision/forward-r88
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact replay tree

Use the [R86 Linux CPU environment](../forward-r86/README.md) with Python
3.12.16 and the same dependency lock. Download these original owner-authorized
files into one local directory with their original names:

| Archive | Role in the restore |
| --- | --- |
| `R88-results-and-replay.zip` | R88 frozen inputs, fixture qualification and test/fit locks. |
| `R87-results-and-replay.zip` | Exact prior experiment and its pinned source/archival checks. |
| `R86-results-and-replay.zip` | Exact controller and historical runtime. |
| `R82-execution-edge-v3.zip` | Original checked historical launcher and fixture compatibility. |
| `R85-complete-audited.zip` | R86's historical integrity anchor. |

```bash
D=research/precision/forward-r88
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r88" --smoke
```

The destination must be new and outside Git. `--smoke` loads the original
launcher and checks predecessor hashes and archived fixture/test/fit locks.
It does not run or score a trial. A Git-only clone is not an exact replay.

To stage already recorded evidence, also put the original
`R88-durable-archive-manifest.json` beside the compact archives and the 24
`R88-test-block-*.zip` files in a `raw-routes/` subdirectory. Those raw blocks
are individually small enough to download. Add `--raw-audit` to the restore
command in a new directory; each block is size- and SHA-256-checked. To
rederive summaries from those existing records, enter the restored directory
and run `python r88/run_r88.py audit --workers N`. That audit consumes the
original locks/fits and archived blocks; it does not generate a new trial
bank. R88 outcome files are intentionally not installed by the restore.

راهنمای کوتاه: بررسی سورس به آرشیو نیاز ندارد. برای بازپخش، بسته‌های اصلی را
کنار هم بگذارید. دستور `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
