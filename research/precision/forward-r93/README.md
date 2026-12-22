# R93 | Graded forgetting versus hard reset

R93 studies a single estimator-memory intervention under fixed, known
actuator delay and unchanged native position and velocity measurements.
It compares the existing Filter80 controller, the existing hard-reset
variant, a graded forgetting rule and a development-only matched-dose
constant-forgetting comparator. Physical short/long pulses, load changes
and viscosity changes are introduced only by the simulator. The controller
does not receive their labels or true parameters.

- [Protocol](PROTOCOL.md): registered comparisons and decision criteria. The
  public reading copy summarizes prior-study motivation; the frozen archive
  preserves the original.
- [Controller](controller93.py), [plant fixtures](plant93.py),
  [observed-history replay](replay93.py), [runner and audit](run_r93.py),
  [paired analysis](analysis93.py).
- [Original replay notes](REPLAY.md) and [public-file checksums](SOURCE-SHA256.json).

No split generator, actual cases, fit/receipt data, raw records, weights,
or outcome reports are tracked here. This source is not evidence of
deployment, hardware performance, or a new RL policy.

## Verify the public sources

```bash
D=research/precision/forward-r93
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact replay tree

Use the [R86 Linux CPU environment](../forward-r86/README.md), Python 3.12.16
and the original dependency lock. Keep these owner-authorized archives with
their original names in one local directory:

- `R93-results-and-replay.zip` (includes the original frozen protocol and locks)
- `R92-results-and-replay.zip`, `R91-results-and-replay.zip`,
  `R90-results-and-replay.zip`, `R89-results-and-replay.zip`,
  `R88-results-and-replay.zip`, `R87-results-and-replay.zip`
- `R86-results-and-replay.zip`, `R82-execution-edge-v3.zip`,
  `R85-complete-audited.zip`

```bash
D=research/precision/forward-r93
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r93" --smoke
```

Choose a new directory outside the clone. The optional smoke test loads the
original CLI and verifies the hashes, predecessor inputs, and frozen,
fixture, development, holdout and fit locks. It does not generate or score
cases. The restore stages inputs only, not precomputed R93 outcomes.

For an archive-only audit, place `R93-durable-archive-manifest.json` beside
the compact archives and all 26 `R93-*-block-*.zip` route shards (2 fixture,
6 development, 18 holdout) under `raw-routes/`. Add `--raw-audit` to the
restore command in a new destination. This checks each shard's original
byte count and SHA-256 but does not execute the audit. To rederive the
archived holdout metrics using the original development lock, run
`python r93/run_r93.py audit --workers 6` from the restored directory.
It reconstructs observed histories and selected integration substeps;
it does not generate new experimental trajectories or independent evidence.

راهنمای کوتاه: بررسی سورس به آرشیو نیاز ندارد. برای بازپخش، بسته‌های اصلی را
کنار هم بگذارید. دستور `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
