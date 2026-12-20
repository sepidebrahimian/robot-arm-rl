# Reproduce R18
R18 is separate from the frozen original DDPG study and performs no training. Prepare the R17 dependencies and checkpoint layout as in R17_RUN.md; recover teacher 11/22 and R17 teacher 33 with lock-{11,22,33}.json. In a separate fresh output directory place r18.py, finish.py and R18_PROTOCOL.md. Use:
```bash
export R18_REPO=/absolute/path/to/robot-arm-rl
export PYTHONPATH="$R18_REPO/src"
python r18.py freeze
python r18.py primary
python r18.py transfer
python r18.py excite
python finish.py
```
For a rerun, use a fresh directory, or regenerate from the archived scenarios.csv and report separately. The drive artifact includes all requested data. The CPU NumPy actors are verified against the archived Stable Baselines actor outputs on 200 seeded vectors per actor within 2e-6 normalized torque. As a sensitivity check, no regularization, timing or method selection was changed after scenario freeze. Per-method closed-loop causal estimates can differ due to different measured histories even under matched noise.
