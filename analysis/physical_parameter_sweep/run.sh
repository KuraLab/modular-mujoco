#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"
sim=${SIM_PYTHON:-../../.venv/bin/python}
report=${REPORT_PYTHON:-python3}
workers=${WORKERS:-22}
mkdir -p data figures
"$sim" experiment.py --workers "$workers"
"$sim" diagnostics.py --workers "$workers"
"$report" summarize.py
"$sim" closed.py --workers "$workers"
"$sim" refine.py --workers "$workers"
"$report" evaluate.py
"$report" figures.py
"$report" verify.py
