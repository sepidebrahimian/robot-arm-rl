# R95 | Fixed abstention on frozen residual actors

R95 compares three uses of the same validation-selected R94 actors:
always on, multiplied by a fixed causal gate, and multiplied by a static
scale selected solely to match residual dose on development data.
The actuator, base controller, sensing path and actor weights are
unchanged. This is the terminal controlled diagnostic; it neither trains
nor deploys a policy and cannot start another stage.

- [Protocol](PROTOCOL.md): exact comparisons, matching and guard rules.
- [Policy wrapper](policy95.py), [study runner](run_r95.py),
  [dose selection and analysis](analysis95.py).
- [Original replay notes](REPLAY.md) and [public-file checksums](SOURCE-SHA256.json).

The public protocol, policy wrapper and runner are reading copies: they remove
private seed and selected-comparator literals and prior unpublished outcomes.
The executable replay tree restores the byte-exact originals from the frozen
archive. Git never contains exact split recipes, cases, actor weights, fits,
selected scalar values, raw traces, receipt values, or outcome reports.

## Verify the public sources

```bash
D=research/precision/forward-r95
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact owner archive

Use the [R86 Linux x86-64 CPU environment](../forward-r86/README.md),
Python 3.12.16 and the original dependency lock. Keep these owner-authorized
files in one local archive directory with their original names:

- `R95-results-and-replay.zip` and `R95-durable-archive-manifest.json`.
- `R94-results-and-replay.zip` and `R94-durable-archive-manifest.json`,
  plus its five validation-selected original actor ZIPs in `checkpoints/`.
- `R93-results-and-replay.zip`, `R92-results-and-replay.zip`,
  `R91-results-and-replay.zip`, `R90-results-and-replay.zip`,
  `R89-results-and-replay.zip`, `R88-results-and-replay.zip`,
  `R87-results-and-replay.zip` and `R86-results-and-replay.zip`.
- `R82-execution-edge-v3.zip` and `R85-complete-audited.zip`.

```bash
D=research/precision/forward-r95
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r95" --smoke
```

Use a new private destination outside the clone. The optional smoke test
loads the original CLI and checks original ancestry, actors, fixture, fit,
selection, scalar and qualification locks. No checkpoint is deserialized;
no model is trained, simulated, or scored.

To restore the full evidence and audit input tree, add `--raw-audit` and
use a new destination. Keep the 46 original development ZIPs in `dev/`,
all 108 individually readable qualification parts in `raw/` and all 12
archived metrics ZIPs in `metrics/`. Staging checks each original checksum,
case/role or receipt metadata, and the recombined original metrics stream.
The exact saved metrics go to `r95/archived-evidence/`, not to `r95/run/`.

To independently rederive the audit from the restored records, run
`python r95/run_r95.py audit --workers 8` from the restored directory.
This separate, explicit command reconstructs archived histories and
selected integration substeps with the pinned owner checkpoints; it does not
train or launch new qualification trajectories. Do not supply arbitrary
checkpoint or pickle files.

راهنمای کوتاه: بررسی سورس به بستهٔ خصوصی نیاز ندارد. برای بازپخش، بسته‌های
اصلی را بدون تغییر نام کنار هم بگذارید. `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
