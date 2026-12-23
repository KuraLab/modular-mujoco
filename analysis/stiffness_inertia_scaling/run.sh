#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"
sim=${SIM_PYTHON:-../../.venv/bin/python}
report=${REPORT_PYTHON:-python3}
workers=${WORKERS:-23}
mkdir -p data/trials figures
"$sim" run_open.py --workers "$workers"
"$sim" resolution.py --workers "$workers"
"$report" reduce_grid.py
"$sim" feedback.py --workers "$workers"
"$report" regression.py
"$report" shapes.py
"$report" figures.py
"$report" verify.py
