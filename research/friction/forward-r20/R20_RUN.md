# R20 reproducibility and resume
Use repository research branch c16286c0d23b426255b098d435e5f07dc320ee2a or a later revision with the same R17 files; Python and SB3 as in R17_RUN.md. Put forward-r18, forward-r19, and forward-r20 in sibling directories. Recover r18.py/scenarios.csv from the private R18 archive and seed 61–63 coverage weights plus frozen-cases.csv from the private R19 training checkpoint. Preserve the final R20 frozen-cases.csv and freeze.json in this directory before any training.
```bash
export R18_REPO=/absolute/path/to/robot-arm-rl
export PYTHONPATH="$R18_REPO/src"
python r20.py train 61
python r20.py train 62
python r20.py train 63
# only after all three locks are present:
python r20.py screen primary
python r20.py screen transfer
python r20.py screen excite
python finish.py
```
If a training run is interrupted, rerun only its incomplete seed with same hashes and output location. Confirm matching checkpoint hashes with each lock after training. If an evaluation is interrupted, rerun only its incomplete route (no route is used in training or selection). The frozen training-reference family grid differs from the blind transfer and excitation paths. Never use score results to adjust and re-evaluate these holdouts. All frozen inputs and causal method definitions are versioned, and no new reinforcement learning is run.
