#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$PWD/../r42/pinned/src:$PWD/../r42 MPLCONFIGDIR=$PWD/.mpl
P=../env/bin/python
mkdir -p .mpl logs
"$P" runner.py freeze | tee logs/preflight.log
pids=()
n=0
for s in 46101 46202 46303 46404 46505; do
 for a in native dual; do
  "$P" runner.py train "$s" "$a" > "logs/${s}-${a}.log" 2>&1 &
  pid=$!
  pids+=("$pid"); n=$((n+1))
  printf '%s %s pid %s\n' "$s" "$a" "$pid" | tee -a logs/pids.txt
  # First eight single-threaded jobs; remaining pair starts after two exits.
  if [[ $n -ge 8 ]]; then wait -n; fi
 done
done
# wait without pid covers live jobs; verify every model selection before holdout.
wait
for s in 46101 46202 46303 46404 46505; do for a in native dual; do
 test -s "${s}-${a}/selected.json"
done; done
"$P" runner.py screen | tee logs/screen.log
