#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
models=$1
out=${2:-results/revision}/tiles
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
awk -F, 'BEGIN {OFS=","} $1=="moving" && $3>=119 {$1="cold"; $3-=119; print}' "$out/trace.csv" > "$out/cold.csv"
echo 'cold 4 121' > "$out/cold.txt"
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer src/reset/coord.cu -o "$w/bench"
DETAILS="$w/detail" CONTINUOUS="$out/cold.wall" "$w/bench" "$models/cells.bin" "$out/cold.csv" "$out/cold.txt" 5 1 final | gzip -n >"$out/cold.csv.gz"
gzip -nc "$w/detail" >"$out/cold.audit.gz"
