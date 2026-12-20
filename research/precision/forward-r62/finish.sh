set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=$PWD/.mpl
# Freeze passed and screen writes each complete score JSON; do not score partially written shards.
for k in {1..1440}; do
 if [[ $(find run -name 'scores-*.json' | wc -l) = 8 ]]; then break; fi
 sleep 5
done
test "$(find run -name 'scores-*.json' | wc -l)" = 8
../env/bin/python audit.py >logs/audit.log
../env/bin/python report.py >logs/package.log
