# R96b — stronger same-information analytical residual comparator

This phase compares a fixed 40-candidate deterministic family with the previous R94 frozen DDPG actors. The plant, sensor, residual direction, normalized action allocation and caps are unchanged. Development selection is separated from independent qualification; both risk-first and accuracy-first contextual selections are fixed before evaluation.

The public sources are for inspection. Exact reconstruction requires the owner's authorized R94 runtime tree, original frozen R96b protocol ZIP (including private bank-generation source and case files), original selected R94 checkpoints, R96b fixture/dev/test fit and selection receipts, and the original raw ZIP shards. No private seeds, split recipe, bank files, fitted values, selected policies/weights, raw data or results are committed.

Use the same CPU Python environment as R94. Restore the private archives with original filenames into a new workspace, preserving sibling directories `r94` and `r96b`. Never deserialize third-party checkpoints.

For archived outcomes only (no new physical runs):
```bash
cd r96b
python audit96b.py dev
python audit96b.py test
python analyze96b.py
python plot96b.py
```
The audit verifies every case/arm identity and recomputes all saved metrics from the raw arrays; it checks exact t30/det00 array parity and computes raw hashes. Analysis uses the predeclared paired route-cluster intervals and guard rules. The runner is separately retained so the registered protocol can be reproduced from the exact original private files; do not use qualification outcomes for parameter selection.

This is simulator-only research. A narrow accuracy comparison is not proof of global RL superiority, protection qualification, or hardware performance.
