# R23 reproduce or resume
Use project dependencies and R22 technical source SHA 3594f205d346408dbb2e74d3175a5fd0521c58da or compatible later, with R23_REPO pointing to the project. Preserve freeze.json and the two case-file SHA-256 values. If refreezing on a new workspace, recover exact R21/R22 frozen-cases.csv into sibling r23-recovery as R21-frozen-cases.csv / R22-frozen-cases.csv, verifying historical hashes in the protocol.
```bash
export R23_REPO=/absolute/path/to/robot-arm-rl
python r23.py screen validation periodic
python r23.py screen validation harmonic
python finish.py select
# Run only if selection-lock.json contains a non-null selected method:
python r23.py screen confirmation periodic
python r23.py screen confirmation harmonic
python finish.py report
```
For a completed route preserve the existing trace/metrics; rerun only a missing/incomplete route with the exact archived cases. There is no model training or tuning on confirmation.
