# Replay or resume the R19 coverage pilot
This is supervised imitation, not reinforcement learning and not a modification of the original DDPG study. Restore the commit containing R17 and its runtime dependencies. The root output structure is two sibling directories, forward-r18 (with r18.py, plus R18 scenarios.csv for freshness asserts) and forward-r19 (this protocol, r19.py, and finish.py). Point R18_REPO at the private checkout, and PYTHONPATH at its src. Keep archive/final outputs separate from future executions.
```bash
export R18_REPO=/absolute/path/to/robot-arm-rl
export PYTHONPATH="$R18_REPO/src"
python r19.py freeze
python r19.py train 61
python r19.py train 62
python r19.py train 63
# Once three locks and six checkpoint files exist:
python r19.py screen primary
python r19.py screen transfer
python r19.py screen excite
python finish.py
```
Training does not open the blind scenario rows; it only verifies a precomputed SHA-256 without using the values for design or fitting. Model validation uses independent synthetic torque labels. The six fixed-epoch checkpoints, blind evaluated test cases, and traces are archived for replay. Holdout transfer and excitation paths are distinct parameter draws from the same trajectory families as coverage training, not separate trajectory families.
