# R99 / R100 — causal total-command-aware residual projection

A single bounded scalar projection on top of frozen policies, with identical base Filter80, sensor path, motor caps, inertia direction, receiver and policy inputs. At each hold, the allocator uses only the current base, known feasible residual interval/ray, previous **issued** command and previous base. The relative total-command interval includes zero, and identity bypass is exact. This is not a guarantee of absolute motor slew or hardware safety.

R99 is a development-only stage. All candidate slacks and the independent R100 bank are locked before any fit. One common slack is selected only on the analytical development comparator, then evaluated without retuning on the independently locked bank. No network is trained or updated.

These public reading copies use symbolic analytical labels; for exact digest verification restore the owner's original frozen archive/runtime source, private bank generator/cases, fits, selection and R94 actor files. No private split seeds, selected candidate/threshold values, weights, raw records or outcome reports are published.

Use the original CPU environment and original sibling folders `r99` and `r100`. Archive audit commands:
```bash
cd r99
python analyze99.py dev-audit
python analyze99.py test-audit
python analyze99.py analyze
python plot99.py
```
The second through fourth commands require the exact R100 archived raw after its separate qualification stage. The audit reconstructs all saved metrics, projection intervals, causal memory and relative command bounds; no new plant rollout, fit or selection occurs in the audit. R100 is a scientific review checkpoint, not a deployment claim.
