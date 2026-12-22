# R92 | Offline attribution of endpoint-velocity error

R92 follows [R91](../forward-r91/README.md). On the unchanged native Filter80
donor motions, it crosses nominal versus true plant parameters with estimated
versus true prior state in the same endpoint correction. Only archived,
already elapsed intervals are used for the diagnostic. A separate exact
offline correction distinguishes acquisition error from model approximation.
The privileged inputs are never used by a controller. This source is not
evidence of an improved online controller, hardware performance, or RL.

- [Protocol](PROTOCOL.md): registered causal and oracle lanes, error accounting
  and decision rules. This public reading copy generalizes one owner reference;
  the frozen archive retains the exact original.
- [Passive diagnostics](passive92.py), [runner and archive audit](run_r92.py),
  [paired factorial analysis](analysis92.py).
- [Original replay notes](REPLAY.md) and [public-file checksums](SOURCE-SHA256.json).

Split code and numerical test splits, calibration records, archived data,
and reports are held separately. A Git-only clone is not an exact replay.

## Verify the public sources

```bash
D=research/precision/forward-r92
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact replay tree

Use the [R86 Linux CPU environment](../forward-r86/README.md), Python 3.12.16 and
the original dependency lock. Keep these owner-authorized archives with their
original names in one local directory:

- `R92-results-and-replay.zip` (includes the original frozen protocol and locks)
- `R91-results-and-replay.zip`, `R90-results-and-replay.zip`,
  `R89-results-and-replay.zip`, `R88-results-and-replay.zip`,
  `R87-results-and-replay.zip`
- `R86-results-and-replay.zip`, `R82-execution-edge-v3.zip`,
  `R85-complete-audited.zip`

```bash
D=research/precision/forward-r92
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r92" --smoke
```

Choose a new directory outside the clone. The optional smoke test loads the
original CLI and verifies the hashes, predecessor inputs, and frozen,
fixture, test, and fit locks. It does not generate or score cases. The
restore stages input evidence only, not precomputed R92 outcomes.

For an archive-only audit, place `R92-durable-archive-manifest.json` beside
the compact archives and all 18 `R92-test-block-*.zip` route shards under
`raw-routes/`. Add `--raw-audit` to the restore command and use a new
destination. Staging checks each shard's original byte count and SHA-256 but
does not run the audit. To independently rederive the audit from the restored
records, run `python r92/run_r92.py audit --workers 6` from the restored
directory. This reconstructs the passive diagnostics from recorded inputs
and verifies selected archived integration substeps. It does not generate
new physical trajectories or provide independent new evidence.

راهنمای کوتاه: بررسی سورس به آرشیو نیاز ندارد. برای بازپخش، بسته‌های اصلی را
کنار هم بگذارید. دستور `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
