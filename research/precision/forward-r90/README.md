# R90 | Same-motion decomposition of derived-velocity error

The physical donor in this simulation is the unchanged R88 native-measurement
Filter80 controller. Eight **offline** variants cross the presence of recorded
angle noise, angle rounding and fixed causal exponential smoothing. They all
use the same measured-motion record and the same backward difference. No
variant feeds back into the actuator. This is the final study in this research
series; no additional controller was trained, tuned or promoted.

- [`passive90.py`](passive90.py): the passive observation and error decomposition.
- [`run_r90.py`](run_r90.py): original experiment and archived-record audit.
- [`analysis90.py`](analysis90.py): same-motion contrasts and signed cross terms.
- [`SOURCE-SHA256.json`](SOURCE-SHA256.json): exact archived public source digests.

The deterministic private bank generator, literal seeds, cases, fits, raw
trajectories, and reports are not published in this repository.

## Check the public source

```bash
D=research/precision/forward-r90
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact replay tree

Use the [R86 Linux CPU environment](../forward-r86/README.md), Python 3.12.16
and the same dependency lock. Download these original owner-authorized
archives into one local directory with their original names:

| Archive | Role in restore |
| --- | --- |
| `R90-results-and-replay.zip` | R90 frozen source, fixture qualification and receipt/fit locks. |
| `R89-results-and-replay.zip` | Exact fixed-gain study provenance. |
| `R88-results-and-replay.zip` | Exact donor sensing path and frozen dependency. |
| `R87-results-and-replay.zip` | Exact prior experiment and archive lineage. |
| `R86-results-and-replay.zip` | Exact controller and historical CPU runtime. |
| `R82-execution-edge-v3.zip` | Original checked historical launcher and fixture compatibility. |
| `R85-complete-audited.zip` | Historical integrity anchor required by R86. |

```bash
D=research/precision/forward-r90
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r90" --smoke
```

Use a new destination outside Git. `--smoke` loads the original entry point,
checks the exact predecessor archives and validates the original freeze,
fixture, test and fit locks. It does not generate or score a trial. A Git-only
clone is not an exact replay.

To stage already recorded evidence, add the original
`R90-durable-archive-manifest.json` beside the compact archives and the 12
`R90-test-block-*.zip` files in a `raw-routes/` subdirectory. Add
`--raw-audit` to the restore command in a new directory; each block is size-
and SHA-256-checked. To rederive the audit from those records, enter the
restored directory and run `python r90/run_r90.py audit --workers N`.
The audit reconstructs measurements from archived records and checks selected
archived substeps, with no new physical trajectories. R90 outcome files are
not installed by the restore, so the audit writes separate fresh outputs.

راهنمای کوتاه: بررسی سورس به آرشیو نیاز ندارد. برای بازپخش، بسته‌های اصلی را
کنار هم بگذارید. دستور `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
