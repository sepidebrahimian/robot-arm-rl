# R83 exact executable and stage restoration

Restore the R83 freeze and exact R82 upstream replay archives into the established Linux CPU reproduction tree (the SHA references are in the R83 freeze). The two original R83 fixture shard ZIPs physically execute unchanged through `env/bin/python r83/run_r83.py fixture --block N`. To finish qualification or replay saved later blocks, extract `R83-execution-edge-v2.zip` at `work/r83/`, then extract its included `R83-qualify-replay-only-v2.zip` there as well, preserving all original ZIPs as byte-exact inputs. This supplies one scoped QA probe from saved traces and checks both real future-event and synthetic future-noise independence. It does not change policy forecasts or test criteria. Use:

`PYTHONDONTWRITEBYTECODE=1 env/bin/python -u r83/run_checked_r83_v2.py qualify`

After durable fixture qualification, use that same entry point for `fit-dev`, `dev --block N`, `select-dev`; only if qualification passes, `lock-test`, `fit-test`, and `test --block N`. All route blocks and both exact fit/lock files are in the recovery pack. Reuse rather than rerun committed blocks. With all test blocks present, run the preconfirmed reporting wrapper:

`PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/r83/.mpl" env/bin/python -u r83/audit_r83.py`

The audit reconstructs candidate forecasts, target alignments, and guard/route decisions without additional simulated episodes. Running the endpoint audit cannot apply the candidate to any command. The source does not train a policy or start R84.
