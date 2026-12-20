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

## Dynamics, observations and time convention

The simulated rigid vertical arm obeys
`M(q) q_ddot + C(q,q_dot) + G(q) + B q_dot = tau`.
Angles are measured from the horizontal. Gravity loads and coupling
are reconstructed from kinematics and the link-center inertias; a tip
payload is a point mass. The nominal controller computes
`a* = q_ref_ddot + Kp(q_ref-q) + Kd(q_ref_dot-q_dot)`
using the nominal model to form raw torque. Gains are 64 and 16 and
both methods share the actuator bounds ±20 and ±8 N m. The plant and
controller never share the uncertain test parameters with the actor.

Ordinary decisions hold torque through ten RK4 steps at 0.002 s,
so the actor period is 0.020 s. The state starts at the fixed initial
reference plus the scenario's angle offsets, with zero velocity.
The ten normalized observations encode angle, angular speed and
position/velocity/accelerative reference terms. Specifically they
are each 2D: `q/pi`, `dq/8`, `(qr-q)/pi`, `(dqr-dq)/10`, and
`ddqr/2`. Two normalized commands in [-1,1] map directly to applied
torques. End the episode on angle or speed limit, or truncate at
200 decisions. For direct control, one reward is
`exp(-E-0.1*V)-0.02*U-10*terminated`, with E and V the mean squared
normalized post-action tracking errors, and U the mean applied action square.

## Held-out evaluation

S08 selected three checkpoints per learning group. The S09 preflight
requires both the exact committed selection manifest and every model SHA,
plus the committed primary and transfer scenarios and unchanged frozen
dynamics and metric code. S09 adds an evaluation CLI and independent
data verifier, not a change to the training algorithm or scientific setup.
Use the first start under case D on the primary path, seed 22, as the
representative trace. Results are primary B–D first, followed by E
(out-of-range mass), F (tip payload) and transfer. There are ten different
starts per case, but only three independent training seeds per group.
