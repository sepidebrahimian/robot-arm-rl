# R25 exploratory direct-torque algorithm comparison
Verified with Python 3.12.16, Torch 2.8.0+cpu, NumPy 2.3.5, Gymnasium 1.2.1, Stable-Baselines3 2.7.1. Use a separate CPU environment with these versions and run from the repository root with a fresh output directory:

```bash
bash research/precision/forward-r25/run.sh /path/to/venv/bin/python "$PWD" /tmp/r25-reproduction
```

Pilot code regenerates the same frozen case tables. It trains 3 paired seeds, picks checkpoints on 12 tune cases without using the 24-case screen, and evaluates the fixed final screen. See the protocol and summary for the paired completion, tracking error and effort. All TD3 nominations failed. For seed 303, the selected 5,000-step TD3 model had zero actor updates and is not evidence of learned performance. No full-budget or hardware conclusion. The [original TD3 paper](https://proceedings.mlr.press/v80/fujimoto18a.html) is method provenance, not a reproduction benchmark here.
