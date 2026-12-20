# R32: offline audit of causal estimates under noise

This is a fixed-policy diagnostic, not reinforcement learning and not a controller change. Physical truth is recorded for offline scoring, not provided to the controller. See the protocol and the paired, plant-level summary before interpreting.

Create an independent worktree or checkout. Use Python 3.12 and these pinned dependencies, then run in an empty scratch copy of this versioned directory with sibling R23/R30 scripts present (or in the dedicated worktree). From repository root:

```bash
export R23_REPO="$PWD"
cd research/friction/forward-r32
export MPLCONFIGDIR="$PWD/.mpl"
python r32.py replay periodic
python r32.py replay harmonic
python audit.py
python plot.py
```

Keep the included frozen case table and hashes unchanged. Do not rerun freeze; historical case-table hashes already record disjointness checks and the public subset is for replay only. The candidate R33 note is a proposal, not an R32 result.
