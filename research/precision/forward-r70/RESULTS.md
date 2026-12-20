# R70: direct learned residual around a disturbance observer

All 576 held-out attempts completed (four reference controllers and five DDPG seeds, each over 64 fixtures). All five seeds trained for 48,000 decisions. Checkpoints were picked only on the separate validation split.

Pooled late elbow RMSE (deg): rest 0.25733 for the learned hybrid vs 0.30673 for the best reference (R68); moving 0.24344 vs 0.34308 for the best reference (R57). The exact moving gain was 0.099646 deg, below the prespecified 0.10 deg minimum. Relative to the deterministic disturbance observer, pooled shoulder RMSE increased from 0.145 to 0.332 deg at rest and from 0.139 to 0.346 deg in motion. No seed passed the full gates in either tier. This is a hybrid setup and does not establish either universal superiority or inferiority of pure DDPG.

An independent check replayed 115,200 applied controller decisions and 5,616 native RK4 checkpoints. Torque limits were identical across controllers; no higher actuator budget was used.

Freeze SHA-256: `313b672e1b54b5a0f59f905dfde8d13c39bb2276d0472c0b916c15ffc84967f0`.
