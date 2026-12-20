# Proposed next diagnostic: is the friction signal informative enough?
Not run. Do not copy R17 screen cases into training or tune.
Freeze primary and transfer motion references, a separate friction-exciting
trajectory validated for equal angle/speed/torque caps, three start offsets,
and a paired fresh B/C/D panel under clean and mild noise. Run classical nominal,
adaptive computed torque with the same causal estimator as the actor, and frozen
contextual imitation against frozen context-disabled inference. Mark zeroed
estimated channels as a sensitivity probe, not a fully equal-training ablation.
Optionally add *oracle* friction input on the frozen neural policy on diagnostics
only, to separate estimator noise from action approximation; oracle outputs must
never be used as online policy evidence. Retain the joint-wise observability
matrix, friction-estimation error over time, torque peaks, completion, and RMSE.
If only the oracle removes friction regression, improve observability/estimation
and test with fresh cases. If even the oracle fails, tighten imitation precision
or target the policy function class, and measure its contribution before doing
more return refinement. For any proposed improved controller, compare against
adaptive computed torque on exactly the same new blinded cases. Account for
excitation cost and never call a different reference an accuracy improvement.
