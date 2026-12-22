# R94 | A bounded learned residual on a shared torque controller

R94 adds a DDPG scalar residual over the exact native Filter80 base and
compares it with a deterministic residual using the same measurements and
action limits. The checkpoint per training seed and the deterministic
comparator are selected on validation, not on qualification. The protocol
separates tracking gains from operational and actuator constraints. The
source describes a simulation experiment, not a deployment claim.

- [Protocol](PROTOCOL.md): exact matching, causal observations and gates.
  The public reading copy omits the private training seed list and
  unpublished prior-results wording; the original is in the frozen archive.
- [Plant interface and residual](plant94.py), [training and checkpoints](train94.py),
  [evaluation](evaluate94.py), [runner](run_r94.py), [analysis](analysis94.py).
- [Lossless archive transport](transport94.py), [original replay notes](REPLAY.md)
  and [public-file checksums](SOURCE-SHA256.json).

Split code and numerical banks, fitted values, checkpoints, receipts,
raw traces, and score reports are not in Git. The archive commands below
only read owner-authorized local files. They do not download data or run R94.

## Verify the public source

```bash
D=research/precision/forward-r94
python3 "$D/prepare_replay.py" --check-source
```

## Restore the exact CPU replay inputs

Use the [R86 Linux x86-64 CPU environment](../forward-r86/README.md),
Python 3.12.16 and the original dependency lock. Keep these owner-authorized
files together with their unchanged names:

- `R94-results-and-replay.zip` and `R94-durable-archive-manifest.json`.
- `R93-results-and-replay.zip`, `R92-results-and-replay.zip`,
  `R91-results-and-replay.zip`, `R90-results-and-replay.zip`,
  `R89-results-and-replay.zip`, `R88-results-and-replay.zip`,
  `R87-results-and-replay.zip`, `R86-results-and-replay.zip`.
- `R82-execution-edge-v3.zip` and `R85-complete-audited.zip`.

To stage only the signed-off frozen, fixture, development, validation selection,
qualification and fit records:

```bash
D=research/precision/forward-r94
python "$D/prepare_replay.py" --archives /path/to/authorized/archives \
  --workspace "$HOME/robot-arm-replay-r94" --smoke
```

For a complete restore of the inputs an archive-only audit needs, choose
another new destination outside Git and add `--raw-audit`. Put these
additional authorized files under the archive directory:

- `checkpoints/`: the five validation-selected actor ZIPs marked
  `selected` in the durable manifest. No training or deserialization of
  model weights, optimizer state, or pickles happens during staging.
- `validation/`: the nine original `R94-validation-metrics-*.zip` files.
  They are concatenated in their original order and checked against the
  validation selection's full-file checksum.
- `raw-routes/`: the transfer ZIPs listed in the durable manifest. For
  originals under 10 MB, store the canonical ZIP. For oversized originals,
  store both readable halves to rebuild the original byte-for-byte, or
  supply its exact canonical ZIP from the owner archive when neither half
  is present. Every restored canonical is verified against the original SHA-256.

The smoke check loads CLI help and verifies existing provenance, locks,
and selected checkpoint receipts. It does not launch a runner stage or create
new qualification outputs. For a separately requested audit of the already
recorded trajectories, from the restored directory run
`python r94/run_r94.py audit --workers 6`. The stage reads only original
SHA-pinned checkpoints and recorded histories; do not point it at arbitrary
pickle files. This is not a training or new qualification run.

راهنمای کوتاه: بررسی سورس به بستهٔ خصوصی نیاز ندارد. برای بازپخش، بسته‌های
اصلی را بدون تغییر نام کنار هم بگذارید. `--smoke` آزمایش تازه‌ای اجرا نمی‌کند.
