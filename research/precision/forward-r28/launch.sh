#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$1"; repo="$2"; out="$3"
export PYTHONPATH="$repo/src" MPLCONFIGDIR="$(dirname "$out")/.mpl"
d=$(dirname "$0")
cfg="$repo/configs/study.json"
test -f "$out/freeze.json"
date -u +%FT%TZ > "$out/started_utc.txt"
"$P" "$d/r28.py" train --config "$cfg" --out "$out" --seed 28101 >"$out/28101.log" 2>&1 & a=$!
"$P" "$d/r28.py" train --config "$cfg" --out "$out" --seed 28202 >"$out/28202.log" 2>&1 & b=$!
wait "$a";wait "$b"
"$P" "$d/r28.py" train --config "$cfg" --out "$out" --seed 28303 >"$out/28303.log" 2>&1
"$P" "$d/r28.py" screen --config "$cfg" --out "$out" >"$out/screen.log" 2>&1
