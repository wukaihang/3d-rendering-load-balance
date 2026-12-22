#!/bin/bash
set -euo pipefail
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
cd "$(dirname "$0")"
mode=${3:-pressure}
[[ "$mode" == pressure || "$mode" == direct ]]
exec 2> "$out/$mode.log"
nvcc --version >&2
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv >&2
for f in render.cu cache.cu geometry.hpp transfer.cuh; do cmp "../../deploy/rtx4090/$f" "$base/$f"; done
sed '/^int main(/,$d' ../rtx4090-ch3-diagnosis/scale.cu > "$out/refine.inc"
nvcc -arch=sm_89 --fmad=false -std=c++17 -O3 -DTILE=32 -I"$out" -I"$PWD/../rtx4090-ch3-diagnosis" "$mode.cu" -o "$out/$mode"
"$out/$mode" "$base" > "$out/$mode.csv"
