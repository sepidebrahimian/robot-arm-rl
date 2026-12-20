# Exploratory continuation after the frozen 2R study

Base 542e003f9c20b3b609e5ba94bce8a85df3c7e591. No changes to the main
study, its archived model weights or reported findings. Use the same frozen
Python 3.12.16/CPU environment in the top-level README. This branch is
simulation research, not a safety claim, deployment recommendation or proof
of robustness. Every dataset used here is exploratory, and even a promising
average does not imply the friction-only condition improves.

| ID | Is reinforcement learning evaluated? | Procedure |
| --- | --- | --- |
| R12 | Yes: online direct DDPG | Compare two reward variants on a fresh matched screen. |
| R13 | Yes: warm vs cold online direct DDPG; imitation separately | A nominal instructor supplies only offline labels; network alone commands the plant. |
| R14 | No | Causal estimation and adaptive computed-torque diagnostic, not an RL result. |
| R15 | Yes: context-aware imitation and anchored online DDPG, reported separately | Estimated context is built from past applied torque and measured states, not true simulator parameters. |
| R16 | Yes: guarded episodic parameter-space RL, **not** DDPG | Center and limited logit calibrations are learned from training returns, with separate validation and screen. |

All model controllers are direct-torque and enforce the original caps. The
R14 adaptive model controller is explicitly a separate physical diagnostic.

From the repo root, after installation:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m pytest -q
    python research/precision/check_pilot.py
    python research/precision/pilot.py freeze
    # run research/precision/pilot.py train --arm control|precision|progress --seed 11|22|33
    python research/precision/pilot.py screen
    python research/teacher/run.py --config configs/study.json --out runs/teacher-example --seeds 11 22
    python research/context/check_context.py
    python research/context/context_pilot.py --seed 11
    python research/context/context_pilot.py --seed 22
    python research/guarded/guarded_pilot.py

To rerun the R14 physical diagnostic, open a separate scratch output directory
and call the absolute path to this checkout's research/context/identifier_source.py
with arguments: --noise clean --paths primary transfer. Repeat with mild and stress.
Frozen inputs/locks are not edited. Generated weights, raw records and working
files are written under runs/ (not committed). Aggregates are under research/results/.
