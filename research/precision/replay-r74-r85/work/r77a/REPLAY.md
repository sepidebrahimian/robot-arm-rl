# Replay and recovery

Unzip R77A-protocol-frozen.zip into an empty working directory. Check both bundled historical archives:
- R76A-frozen.zip SHA-256 96d6d07bdb10eb3ccf0d96e5e1e046160be6902782059d056270a7de3123eb11
- R76B-protocol-frozen.zip SHA-256 240f2ba5cd55cb0efe96606ede8db1ab50f12bade7143a0bf44a687175d60469

Unzip R76B-protocol-frozen.zip 'r76b/*' into work, unzip R76A-frozen.zip into work, then unzip work/R71-frozen.zip into work. From work, verify sha256sum -c r76a/freeze.sha256 and sha256sum -c r76b/freeze.sha256. Create a Python 3.12 virtual environment with the pinned CPU dependencies. Use local environment variables MPLCONFIGDIR/XDG_CACHE_HOME for local caches. Some historical archive versions include dependency sources checked inside R71 r71.freeze().

Then work/env/bin/python work/r77a/experiment.py prepare-cal, followed by preflight. Run cal --block 0 through cal --block 3. The four output ZIPs include all scores, physical time-series channels and metadata. If restoring existing blocks, extract the verified archives into work/r77a and skip the corresponding simulations. Run choose then static. If selection.json says run_holdout=false, stop; no held-out simulation. If true, run lock-test, save the lock bundle durably, then prepare-test and test --block 0..3. Do not retry a completed shard on scheduler interruption. Model files are fixed and bootstrap paths are entirely contained in the base bundle.
