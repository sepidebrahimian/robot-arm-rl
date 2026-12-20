# robot-arm-rl

Does training DDPG with variable physical parameters help a simulated two-joint
robotic arm track the same reference under model uncertainty? The comparison
is between computed torque, nominal DDPG and randomized DDPG using paired
test cases.

**Status:** S00 implements and validates setup and the study clock only.
No dynamics, learning, or performance claims are included at this stage.

## Install on Linux x86-64, CPU only

Use Python 3.12. Install the tested Linux CPU lock before installing the package.
The lock refers to the official PyTorch CPU wheel index in addition to PyPI.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e ".[dev]"
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -m robot_arm_rl --config configs/study.json
```

Internally: angles in radians, time in seconds, length in meters, mass in
kilograms, and torque in newton-meters. There are ten physics steps per
decision and 200 decisions in one four-second episode.

See [the experimental protocol](reports/protocol.md) and
[stage S00](reports/stages/S00.md).
