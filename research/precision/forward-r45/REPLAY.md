# R45 replay

Tested with Python 3.12.16; torch 2.8.0+cpu, numpy 2.3.5, stable-baselines3 2.7.1, gymnasium 1.2.1, matplotlib 3.10.8. Extract R45-frozen-source.zip at the project workspace root. It contains the native source/configuration under r42/pinned and the fixed baseline wrapper plus causal identifier as r42/run_map.py and r42/identifier_source.py. Extract R45-results.zip into that same workspace's r45_ddpg folder. The frozen experiment sources in both archives are identical.

In r45_ddpg set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, MPLCONFIGDIR=$PWD/.mpl (create on a writable volume), and PYTHONPATH=$PWD/../r42/pinned/src:$PWD/../r42. Use the same frozen JSON file and run the Python commands below. Replaying a model does not retrain it.

    python runner.py screen
    python audit.py

For new training remove the six run directories only in a clean duplicate that preserves the original, then run each of the 6 combinations of seeds 45101, 45202, 45303 and groups zero, payload:

    python runner.py train 45101 zero

Each process produces four model checkpoints and a selection from validation only. The test should be rerun only after all six new models are finished. Avoid writing over the original results. Independent library versions/hardware can yield different retrained policies; report changes explicitly. Preflight key includes code and frozen cases, not these explanatory replay instructions.
