# R15: contextual full-torque actor with conservative DDPG refinement (exploratory)
Bridge from R13 (nominal teacher imitation close, unrestricted online refinement
degraded badly) and R14 (causal observer with adaptive classical diagnostic).
R14's classical adaptive diagnostic is not RL. Run only on a separate research
branch. Any use of supervision is exploratory and separate from the original study.

Runtime policy takes 10 frozen obs plus 4 causal estimates from prior measured
states and applied torques, defaults to nominal at reset and never reads true
parameters for its command. Full torque from network alone, identical clipping
and plant. Online actor/critic updates are genuine DDPG with a normalized-action
anchor to its own offline initialized network, not an external controller in
the control loop. In simulation during pretraining only, use inverse-model
computed torque to label synthetic observations/context pairs. Compare and report
teacher-only policy separately (not RL). Causal context feasibility does not
imply better RL.

Screen: independently generated R15 rows reused by classical, imitation-only
and refined policy, seed 2026122073, five cases per B/C/D-like stratum
from the R12 sampler family but disjoint physical tuples and starts. Two pilot
training seeds 11 and 22; fix 4000 decisions incl. 1000 no-update actor-based
exploration, critic-only first 500 updates, then conservative anchored actor
updates (actor LR 3e-6, critic LR 1e-4, anchor weight 20). Constant normalized
exploration sigma .025. No early candidate selection on screen. Compare
completed and matched RMSE, average effort. No claim of confirmation on 2 seeds;
same strong 25% reduction vs fixed classical across full matched cases with no
failures and no stratum more than 10% worse is only a nomination target.
