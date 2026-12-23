#!/usr/bin/env bash
# Run from anywhere inside the checkout. Keep existing frequency checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"
sim=${SIM_PYTHON:-../../.venv/bin/python}
report=${REPORT_PYTHON:-python3}
workers=${WORKERS:-16}
if [[ -e data/PAUSE ]]; then
    echo 'Paused (data/PAUSE present). Move the marker aside to resume.'
    exit 0
fi
"$sim" measure.py --workers "$workers"
if [[ -e data/PAUSE ]]; then exit 0; fi
"$sim" extend.py --workers "$workers"
"$sim" replay.py --workers "$workers"
"$sim" forces.py --workers "$workers"
"$sim" clock_check.py --workers "$workers"
"$sim" checks.py --workers "$workers"
"$report" analyze.py
"$report" plot.py
"$report" verify.py
