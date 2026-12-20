#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$PWD/r68/.mpl"
export PYTHONPATH=$PWD/r42/pinned/src:$PWD/r42:$PWD/r44a-restored:$PWD/r49:$PWD/r50:$PWD/r54:$PWD/r55:$PWD/r56:$PWD/r57:$PWD/r58:$PWD/r59:$PWD/r60:$PWD/r65:$PWD/r66:$PWD/r67
exec env/bin/python "r68/$1.py" "${@:2}"
