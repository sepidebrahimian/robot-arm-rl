#!/bin/bash
set -euo pipefail
export MPLCONFIGDIR=$PWD/.mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=../r23-env/bin/python
for route in periodic harmonic; do
  $P r26.py screen validation "$route" >"validation-$route.log" 2>&1
done
$P finish.py select > selection.log 2>&1
if $P -c 'import json,sys;sys.exit(0 if json.load(open("selection-lock.json"))["selected"] else 1)'; then
    for route in periodic harmonic; do
      $P r26.py screen confirmation "$route" >"confirmation-$route.log" 2>&1
    done
fi
$P finish.py report > finish.log 2>&1
