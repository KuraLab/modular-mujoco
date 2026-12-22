#!/usr/bin/env bash
# Run from the repository root. Use a fresh output directory for each study.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python_bin=${PYTHON:-.venv/bin/python}
jobs=${WORKERS:-12}
base=${1:-logs/gait}
dest=${2:-analysis/gait/results}
src=analysis/gait

sweep() {
    local mode=$1 name=$2
    shift 2
    "$python_bin" "$src/sweep.py" "$mode" "$base/$name" --workers "$jobs" "$@"
}

sweep open open_coarse --grid .5 5 .5 --duration 28 --burn 12
sweep closed coarse --grid .5 5 .5 --psi -.875 -.5 .125 .5
band=(--grid 2.2 2.9 .05 --k .03)
sweep open open_fine "${band[@]}" --duration 32 --burn 16
sweep open slopes --grid .5 5 .1 --psi -.975 -.025 .025 .975 --duration 28 --burn 12
sweep closed fine "${band[@]}" --sigma 5
sweep closed long "${band[@]}" --sigma 5 --psi .05 .25 .5 .75 .95 --duration 480 --burn 360
sweep closed probes "${band[@]}" --psi -.99 -.01 .01 .99 --duration 60 --burn 15
sweep closed probes_half "${band[@]}" --psi -.995 -.005 .005 .995 --sigma 5 --duration 60 --burn 15
sweep closed weak --w 2.2 2.5 2.8 --k .03 --sigma .1 --psi .125 .25 .375 .5 .625 .75 .875 --duration 360 --burn 60
"$python_bin" "$src/return_map.py" "$base/map" --workers "$jobs"
for pair in '0.1 120' '0.05 120' '0.05 360'; do
    read -r step dwell <<< "$pair"
    sweep continue "path_${step}_${dwell}" --grid 2.2 2.9 "$step" --k .03 --sigma 5 --psi .5 \
        --duration "$dwell" --burn "$((dwell/2))"
done
for dwell in 240 480; do
    sweep continue "kick_$dwell" "${band[@]}" --sigma 5 --psi .5 \
        --duration "$dwell" --burn "$((dwell/2))" --kick .03
done
"$python_bin" "$src/reduce.py" "$base" "$dest/data"
"$python_bin" "$src/plot.py" "$dest/data" "$dest/figures"
