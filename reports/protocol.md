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
