# R16 Guarded episodic parameter-space RL (exploratory; not DDPG)
Goal: preserve the tracking accuracy of the best-performing R15 imitation-only
contextual direct actor while using return to learn bounded calibration.
New experiment, no change to the original DDPG study or the R15 pilots.

The starting point is each of the two R15 imitation snapshots, not the degraded
DDPG refinements. Only six bounded logit calibration parameters of the direct
policy are trained. No PD/nominal control at actor runtime; no real parameter
access, only causal history estimates. Actions pass through tanh and unchanged
torque caps. The objective is episode return, minus joint RMSE, with a large
penalty for failure. Branches R12–R15 did not train or rank on this experiment's
fresh pools. Optimizer: mirrored Gaussian parameter-space perturbations with
paired rollouts, six rounds of three directions and three fresh training
scenarios per fit. Train seed 19061965+model seed. Select checkpoint on 9 separately
generated validation cases, including zero-start model; no screen tuning.
Screen 24 disjoint scenarios from RNG 2026122086, eight per B/C/D-like stratum.
Use fixed classical and unoptimized actor as comparators, matched starts.
Strong nomination requires >=25% RMSE benefit over classical in both pilots
and no failures or stratum >10% worse; zero checkpoint is not an RL gain.
Require independent confirmation with >=3 new seeds and cases before an
assertion about robust superiority. Check whether nonzero selected optimizer
beats imitation-only; distinguish learned contribution from initializer.
