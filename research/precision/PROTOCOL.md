# Direct-torque DDPG precision search: exploratory R12

Base is 542e003f9c20b3b609e5ba94bce8a85df3c7e591. Preserve S00–S11. This is a new,
simulation-only exploratory study, not a proof of safety or physical behavior.

Compare original reward, bounded Huber-distance precision reward and original
reward plus discount-consistent progress potential (zero at physical failure,
not normal time cutoff). All other inputs match: direct full torque, 20/8 Nm
caps, no residual controller, same policy architecture/optimizer, randomized
physics, matching streams, three paired seeds 11, 22, 33 and 10,000 decisions
including 5,000 warm-up. Save at 5k and 10k. Positive ordinary precision reward
and negative terminal penalty avoid incentivizing failure to escape an
unbounded accumulated negative cost. This short pilot is not a full-budget verdict.

Choose checkpoint only on 12 newly seeded tune scenarios (2026122041; 4 per
B/C/D-like stratum): fewest failures, lower mean complete RMSE, then earliest.
Without a complete tune episode the last snapshot is diagnostic only.
Compare on 24 separately seeded screen scenarios (2026122042; 8 per stratum),
same starts/plant/reference and limits, including classical and the archived
randomized DDPG as context. Do not compare unlike episode subsets without
showing completion and pair count. Compute paired absolute/relative RMSE and
effort separately by seed. The original S09 final test does not enter this pilot.

Continuation gate: improve the direct reward-control mean RMSE by >=20% on
joint completions in each seed with at least 12 paired completions; no fewer
screen completions than control. Strong win against classic, before data:
>=25% lower paired mean RMSE, no failures or stratum >10% worse, and
improvement in all three seeds. Even a screen pass is exploratory; only
a new locked confirmation with fresh cases and training seeds can confirm it.
