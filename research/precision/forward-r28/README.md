# R28: direct-torque TD3 failure-penalty pilot

Read the frozen protocol and verification. Use Python 3.12.16, Torch 2.8.0+cpu, NumPy 2.3.5, Gymnasium 1.2.1, Stable-Baselines3 2.7.1, and the same base study sources. From repository root with a fresh output directory:

```bash
export PYTHONPATH="$PWD/src"
PYTHON=/path/to/venv/bin/python
RUN=/tmp/r28-reproduction
"$PYTHON" research/precision/forward-r28/r28.py freeze --config configs/study.json --out "$RUN"
bash research/precision/forward-r28/launch.sh "$PYTHON" "$PWD" "$RUN"
```

This study deliberately changes the training objective only on true failures, not time-limit truncations. The per-step penalty is rescaled so its episode-start discounted contribution is constant. Do not compare raw returns across training objectives as though they are one metric. Compare shared completed tracking and coverage; the three seeds are mixed and no candidate met nomination. A 15k-decision pilot is not a full-budget verdict.
