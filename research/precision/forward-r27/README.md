# R27 post-hoc audit

Uses existing R25 selected checkpoints, frozen cases and the seed-303 TD3 10k diagnostic. Not an independent experiment: no training nor candidate selection. Full traces and model checkpoints are not stored in Git. From the repository root, with the matched installed R25 environment, `PYTHONPATH=$PWD/src`, and the separately archived R25 run directory available:

```bash
python research/precision/forward-r27/r27.py freeze --repo "$PWD" --r25 /path/to/r25/run --out /tmp/r27-run
python research/precision/forward-r27/r27.py run --repo "$PWD" --r25 /path/to/r25/run --out /tmp/r27-run
```

The protocol and compact witness records explain the observed ranking discordances, not their cause during learning. No production claim.
