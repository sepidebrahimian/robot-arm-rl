# R56 replay
Snapshot ZIP embeds unmodified source paths and frozen R55 selections. Extract ZIPs with root neon-work, using the existing native version environment (see R55 case recipes and versions). R56 uses fixed CPU inference only. Original R55 test fits and lock are included because the original raw replay fixture uses them.
- Preserve frozen lock. To recompute raw holdout in a scratch copy: cd r56; bash launch.sh run > rollout.log. This launches the entire deterministic set and overwrites only generated traces/fits/scores. 
- To audit archived evidence, concatenate three JSONL.GZ archive files in part order (gzip multiple members) into run/traces.jsonl.gz, then ../env/bin/python audit.py, then ../env/bin/python report.py. Run report only after audit.
