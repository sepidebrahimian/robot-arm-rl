#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base="$(cd "$(dirname "$0")" && pwd)"
py="$1"; src="$2"; out="$3"
export PYTHONPATH="$src/src"
export MPLCONFIGDIR="$base/.mpl"
run_seed(){ "$py" "$base/r31.py" train --config "$src/configs/study.json" --out "$out" --seed "$1" > "$out/seed-$1.log" 2>&1; }
run_seed 31101 & a=$!
run_seed 31202 & b=$!
wait "$a";wait "$b"
run_seed 31303
"$py" "$base/r31.py" screen --config "$src/configs/study.json" --out "$out" > "$out/screen.log" 2>&1
