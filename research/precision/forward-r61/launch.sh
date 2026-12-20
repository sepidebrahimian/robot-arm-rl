set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$PWD/../r42/pinned/src:$(printf '%s:' "$PWD"/../r{42,44a-restored,49,50,54,55,56,57,58,59,60})
export MPLCONFIGDIR=$PWD/.mpl
mkdir -p logs .mpl
P=../env/bin/python
"$P" r61.py freeze >logs/freeze.log
"$P" r61.py prepare >logs/prepare.log
n=0
for s in 61101 61202 61303 61404 61505; do for a in native mix; do
 "$P" r61.py train --seed "$s" --arm "$a" >"logs/$s-$a.log" 2>&1 &
 echo "$s $a $!" >>logs/pids.txt
 n=$((n+1)); if [[ $n -ge 8 ]]; then wait -n; fi
done; done
wait
for s in 61101 61202 61303 61404 61505; do for a in native mix; do test -s "run/$s-$a/selected.json"; done; done
for p in {0..7}; do "$P" r61.py screen --part "$p" >"logs/screen-$p.log" 2>&1 & done
wait
for p in {0..7}; do test -s "run/scores-$p.json"; done
