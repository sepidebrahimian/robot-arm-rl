# R77c trace serialization compatibility correction

The first confirmation block attempted to run after the original execution lock was archived and the standard 128 linked calibration fits were prepared. It stopped before any complete block or row scores were emitted: the R68/adaptive score adapter called Python dict.update with two positional metadata dictionaries. This happened after the physical rollout for the current extra benchmark, before serialization. No outcome from the failed attempt was read or used.

The shim corrects only the post-integration metadata merge (one argument formed from the disjoint case and regime/route dictionaries). It verifies the original protocol, experiment source and execution lock, checks the exact one-expression substitution, and leaves all original files byte-for-byte unchanged. No plant, inputs/observations, route/case parameters, seeds, fit, candidate, comparator behavior, residual limit, acceptance criterion or scores changed. The same test fit file is reused. Development remains untouched.

Replay: use the frozen protocol as written. For test commands use
  env/bin/python r77c/compat_trace_meta.py test --block N
with this file beside experiment.py. Obtain the compatibility provenance before test by running only --verify-only; the test gate/runner and audit remain those of the original archived protocol. Rerun only uncommitted blocks after an error.
