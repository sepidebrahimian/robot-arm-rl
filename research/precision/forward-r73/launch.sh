#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=../r72:../r71:../r70:../r68:../r67:../r66:../r65:../r60:../r59:../r58:../r57:../r56:../r55:../r54:../r50:../r49:../r44a-restored:../r42/pinned/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec ../env/bin/python -u r73.py "$@"
