#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$1"; repo="$2"; out="$3"
export PYTHONPATH="$repo/src" MPLCONFIGDIR="$(dirname "$out")/.mpl"
d=$(dirname "$0")
cfg="$repo/configs/study.json"
if [ ! -f "$out/freeze.json" ];then "$P" "$d/r25.py" freeze --config "$cfg" --out "$out";fi
if [ "${4:-run}" = prepare ]; then exit 0;fi
for pair in 101 202; do
 "$P" "$d/r25.py" train --config "$cfg" --out "$out" --seed "$pair" >"$out/$pair.log" 2>&1 &
 if [ "$pair" = 101 ]; then a=$!; else b=$!; fi
done
wait "$a";wait "$b"
"$P" "$d/r25.py" train --config "$cfg" --out "$out" --seed 303 >"$out/303.log" 2>&1
"$P" "$d/r25.py" screen --config "$cfg" --out "$out" >"$out/screen.log" 2>&1
