# R21 reproduce or resume
Use the R17 dependencies and verified research branch containing R20. Place forward-r18 with r18.py and scenarios.csv, forward-r19 and forward-r20 with their frozen-cases.csv for novelty checks alongside forward-r21. Preserve this checkpoint's freeze.json and frozen-cases.csv. No R19/R20 model weights are used here.
```bash
export R18_REPO=/absolute/path/to/robot-arm-rl
export PYTHONPATH="$R18_REPO/src"
python r21.py train 71
python r21.py train 72
python r21.py train 73
# After all three ridge locks:
python r21.py screen primary
python r21.py screen transfer
python r21.py screen excite
python finish.py
```
Repeat only an incomplete seed or route with unchanged frozen inputs. Re-run checks from completed trace files. Model states and learned coefficients are simulated; no physical device or new reinforcement learning is used.
