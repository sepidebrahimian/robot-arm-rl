# R84 exact known-delay A/B CPU entry

Restore R83 and R82 by their published replay and recovery archives, keeping their original files untouched. Their SHA-256 anchors are pinned in the R84 freeze. From the established work directory with the same Linux CPU environment set `PYTHONDONTWRITEBYTECODE=1` and execute `env/bin/python -u r84/run_r84.py`:

1. Restore the exact archived protocol and immutable bank metadata or use `freeze` to recreate a new isolated preregistration before any efficacy is inspected. Run `fit-fixture`, both `fixture --block N` files, then `qualify`.
2. Run `fit-dev`, `dev --block 0..7`, then `select-dev`. Save each exact raw route and the developer/negative gate; if ineligible, leave test unscored and run `env/bin/python -u r84/finalize84.py` to report the audited development-only outcome.
3. Only if the dev gate qualified: run `lock-test` and durably retain it, then `fit-test`, then `test --block 0..11`. Save each route. Finalize by `MPLCONFIGDIR="$PWD/r84/.mpl" env/bin/python -u r84/finalize84.py`. This reconstructs commands/metrics from existing raws, computes uncertainty and reports the prereg gate without new physics.

Never overwrite or repeatedly recompute a committed result. Restore exact raw ZIPs and fit/lock bytes if interrupted. Neither entry trains, simulates a variable-latency solution, initiates R85 or contacts a real actuator.
