# R57 replay
Extract ZIPs under a new neon-work tree. The results package includes frozen source and all five selected weights, R56 lock and fits used by the exact prior fixture, and tool versions. For raw trace concatenation join the four extracted run/traces-part?.jsonl.gz gzip members in order into run/traces.jsonl.gz.
- Verify archived arithmetic: `../env/bin/python audit.py`
- Verify fresh native replay and every model action: `PYTHONPATH=../r56:../r55:../r54:../r50:../r49:../r44a-restored:../r42/pinned/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../env/bin/python replay_verify.py`
- Recreate summary: `../env/bin/python report.py`
- Rerun frozen all cases: `bash launch.sh run > rollout.log` (recreates only generated run outputs).
