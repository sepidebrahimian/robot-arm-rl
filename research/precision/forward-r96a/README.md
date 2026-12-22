# R96a — archived residual diagnostic

This is read-only diagnostic analysis on the already completed R94 and R95 experiments. No new physical plant rollout, optimizer update, actor fitting or policy selection is performed. It tests gate timing, sign/band-energy properties in signed and sham events, validation guard categories and local frozen-network sensitivity. It cannot establish closed-loop causation or superiority.

## Reproduction on authorized archive
Use the same CPU Python environment and complete private, owner-authorized runtime tree described by [R94](../forward-r94/README.md) and [R95](../forward-r95/README.md). Place these scripts in a new sibling directory named `r96a` with an empty `run/` subdirectory. Existing R94 archives must have their original names next to R94 code, selected owner checkpoints and `r94/run/{test-cases,test-fits,validation-selection}.json` plus `validation-case-metrics.jsonl`. Existing R95 raw qualification ZIPs are in `r95/raw/`. Do not use any arbitrary checkpoint or external serialization. Actor load checks the selection artifact's pinned SHA; only use the validated owner archive. No raw cases, split seeds, fits, actor weights, individual selection values, diagnostic tables, or outcome report are committed here.

```bash
mkdir -p r96a/run
python r96a/archive_diagnostic.py
python r96a/actor_sensitivity.py
python r96a/summarize.py
```

Prefix replay executes the original controller against already logged observations (not the physical plant). The input hash, command, and actor predictions are checked exactly before perturbations. Batch predictions may differ by float kernel roundoff; sensitivity is descriptive only. Review `PROTOCOL.md` before interpreting output.
