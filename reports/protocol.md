# Experimental protocol

## Research question
Does randomizing modeled masses and joint friction during training change
failure, joint tracking error, or control effort on paired simulated cases?

- Compare `ct`, `ddpg_nominal`, and `ddpg_randomized`.
- Both policies issue the full continuous torque command for each joint. No
  imitation, residual controller, PD add-on, or gravity correction is added
  to the policy output. Only the physical sampling distribution differs
  between the two policy training groups.
- Keep training, checkpoint selection, and held-out evaluation separate.
  Freeze parameters and acceptance rules before final evaluation. Do not select
  scenario traces for appearance or retune on final cases.
- Simulation uses SI units and joint-space tracking of a rigid vertical planar
  2R arm. There is no hardware or safety certification claim.
- Evidence requires numerical checks and inspection of real outputs at each
  gate. Technical completion, study completion, and approval by the researcher
  or supervisor are distinct. A lower DDPG score does not invalidate a study.
- This is a new protocol, not a replication of an earlier imitation-initialized
  experiment. No performance results are asserted at S00.

## Frozen learning protocol (S06)

- Direct-torque DDPG, one critic, ReLU actor/critic with two hidden layers of
  width 128, Adam. Seed 101 is diagnostic only; full runs use 11, 22 and 33
  independently in each group. Fit counts are 100,000 per full run inclusive
  of 5,000 warm-up decisions; each subsequent decision makes one update.
- Stream identifiers 101, 102, 103 and 104 combined with the
  run seed select independent PCG64 streams for reset offset, masses,
  friction and exploration noise, respectively. SB3 seeds the action space,
  PyTorch initialization and NumPy replay sampling separately from those
  streams. No randomization is re-sampled during an episode.
- Check every 5,000 decisions **after** the last update of the block. The
  constant learning rate and cumulative counters continue across blocks.
  Evaluate exactly 12 fixed validation rows without training or exploration.
  Rank by (fewest failures, lowest complete-only mean joint RMSE, earliest
  checkpoint). No complete episode anywhere means no valid checkpoint for
  that run. All six valid selections are required to unlock final evaluation.
- Full runs cannot change the frozen code or configs. Keep the S06 commit,
  config SHA-256 and validation SHA-256 in each full run's manifest.
  Incomplete attempts are preserved and restarted in a new run directory
  unless exact continuation has independently been verified.
