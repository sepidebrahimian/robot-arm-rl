# R71: shoulder-priority residual around DOB

All 1,216 attempts completed on 64 held-out cases with 19 matched controllers. The new scalar DDPG was trained for 48k decisions per seed (five seeds); checkpoint selection used only held-out-from-training validation cases, not test cases. None passed the full preregistered gates in either tier.

In the *descriptive, frozen-policy mechanistic ablation*, projection without retraining brought late shoulder RMSE from 0.314 to 0.144 deg at rest and 0.328 to 0.138 deg in motion. Elbow RMSE went from 0.244 to 0.254 deg at rest and 0.245 to 0.247 deg in motion. The strongest existing comparator elbow RMSEs were 0.23360 deg at rest (R68) and 0.32587 deg in motion (R57). Projected elbow gains in motion (0.07866 deg, 24.1%) were short of the historical 0.10-deg absolute threshold, and the friction-decrease and sham strata remain unresolved. The new scalar learner had higher elbow RMSE (0.347 / 0.336 deg) than the frozen projected policy.

These are simulations with zero sensor delay and common actuator bounds; no claim about hardware, robustness outside this cohort, or whole-controller superiority. Independent audit: 243,200 applied decisions, 11,856 native integration checkpoints, 38 exact fresh replays (7,600 decisions) and 20 checkpoint/validation selections.
