# Causal context feasibility audit

Adaptive-model diagnostic versus fixed nominal computed torque at identical limits. The adaptive diagnostic is **not RL** and has not demonstrated learned-policy superiority. Equal-weight means over 72 pairs per band (12 physical cases × three starts × two paths).

| Sensor band | Nominal RMSE (°) | Adaptive RMSE (°) | Reduction | Paired wins | B / C / D reduction | Mean effort nominal → adaptive |
|---|---:|---:|---:|---:|---|---|
| clean | 1.01786 | 0.24127 | 76.30% | 60/72 | 80.84% / 1.38% / 83.24% | 289.67 → 289.75 N²·m²·s |
| mild | 1.01800 | 0.24258 | 76.17% | 60/72 | 80.74% / 0.79% / 83.17% | 289.68 → 289.78 N²·m²·s |
| stress | 1.02366 | 0.32695 | 68.06% | 48/72 | 74.75% / -35.74% / 78.12% | 289.97 → 290.48 N²·m²·s |

The reduction target of 25% concerns the aggregate diagnostic, not individual cases; the friction-only condition is the counterexample. Relative changes are particularly fragile there because the baseline is already near 0.22°. Per-path and subgroup results, descriptive cluster resamples, and individual rollouts are preserved in JSON.

| Sensor band | Mass MAE at 0.5 s (kg) | Friction MAE at 0.5 s (N·m·s/rad) | Mass MAE at 4 s (kg) | Friction MAE at 4 s (N·m·s/rad) | Median Gram condition |
|---|---|---|---|---|---:|
| clean | 0.00782, 0.00179 | 0.00707, 0.00563 | 0.00081, 0.00023 | 0.00202, 0.00256 | 13131 |
| mild | 0.00780, 0.00176 | 0.00781, 0.00568 | 0.00100, 0.00034 | 0.00234, 0.00261 | 13156 |
| stress | 0.01657, 0.00455 | 0.01271, 0.00710 | 0.01093, 0.00386 | 0.00584, 0.00297 | 13010 |

The mass signal appears quickly because acceleration, position, and gravity jointly excite mass-dependent columns and joint torques are assumed accurately measured. Friction signatures are small during these relatively slow movements, vanish at rest, and occupy the least-excited directions. Integrated regression removes direct acceleration differencing, not errors-in-variables. Lower Gram eigenvalues, sensor offsets, mismatched geometry, derivative estimation and payload can all upset estimation; no hardware inference. Neither extra exploration nor true hidden values were fed to the estimator; no queued action or observation from the future was used.

Recommendation: if an RL experiment is allocated, first try the two estimated mass features plus causal confidence/time as actor context and retain a matched no-context arm. Do not mix the policy's command with computed torque. Trigger a fresh test with independent seeds and cases before stating that learned control is superior.
