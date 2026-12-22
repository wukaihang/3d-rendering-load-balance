#!/bin/bash
set -euo pipefail
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
cd "$(dirname "$0")"
exec 2> "$out/scale.log"
nvcc --version >&2
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv >&2
for f in render.cu cache.cu geometry.hpp transfer.cuh; do cmp "../../deploy/rtx4090/$f" "$base/$f"; done
(cd "$base"; sha256sum -c SHA256SUMS >&2)
nvcc -arch=sm_89 --fmad=false -std=c++17 -O3 -DTILE=32 scale.cu -o "$out/scale"
for lvl in 0 1 2; do "$out/scale" "$base" "$lvl" > "$out/level$lvl.csv"; done
bash bisect.sh "$base" "$out"
