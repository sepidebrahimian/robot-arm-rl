# R60 deterministic replay
Extract archives under a clean neon-work tree. Result bundle includes pinned native source, exact R59 code, R58 fixtures and fits, R55 snapshots and code versions. Join the four extracted run/traces-part?.jsonl.gz gzip members in order as r60/run/traces.jsonl.gz.
- Verify archived arithmetic and CV/raw queue alignment with ../env/bin/python audit.py.
- Reconstruct every actor decision and rerun 42 fresh case-method episodes with PYTHONPATH=../r59:../r58:../r57:../r56:../r55:../r54:../r50:../r49:../r44a-restored:../r42/pinned/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../env/bin/python replay_verify.py.
- Recreate summary with ../env/bin/python report.py.
- Rerun the frozen 1,008 matched attempts from a scratch copy with bash launch.sh run > rollout.log. This recreates only generated run outputs. Same frozen snapshots, no training or selection.
