#!/bin/bash
set -euo pipefail
data=$(realpath "${1:?data directory containing R1 and R2}")
cd "$(dirname "$0")"
repo=$(realpath ../../..)
out=$(mktemp -d)
echo "output: $out"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -I "$repo/deploy/rtx4090" render_views.cu -o "$out/run"
trace="$repo/outputs/geo-matrix-20261222/交互状态序列.csv"
"$out/run" "$data" "$trace" "$out" > "$out/render.csv"
"$out/run" "$data" "$trace" "$out" contrast
python3 codec.py "$out" | tee "$out/codec.log"
python3 replay.py "$out"
python3 effect.py "$out"
python3 delivery.py "$out"
python3 ablate.py "$out"
python3 wait_sensitivity.py "$out" > "$out/waits.csv"
python3 envelope.py "$out"
python3 report.py "$out" | tee "$out/tables.txt"
