# R58 deterministic replay
Extract the archives under a clean neon-work tree. The results bundle includes frozen upstream source, prior exact R57 fixture metadata, five frozen R55 selected model weights, case plan, summary, scores, CSV and versions. Join the six extracted run/traces-part?.jsonl.gz gzip members in order as r58/run/traces.jsonl.gz.
- Verify archived arithmetic and queue alignment with ../env/bin/python audit.py.
- Reconstruct all policy commands and rerun 34 whole fresh matched case-method episodes with PYTHONPATH=../r57:../r56:../r55:../r54:../r50:../r49:../r44a-restored:../r42/pinned/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../env/bin/python replay_verify.py.
- Recreate evidence with ../env/bin/python report.py.
- Rerun locked experiment in a scratch copy with bash launch.sh run > rollout.log. This intentionally regenerates dynamic run files.
- If an episode terminated before event, ev is null and movement metrics are unavailable; retain the episode and failure reason. Late/early scores may be null; failure remains in denominator. No volatile training parameters or tuning.
