#!/bin/bash
set -euo pipefail
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
cd "$(dirname "$0")"
exec 2> "$out/diagnostic.log"
nvcc --version >&2
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv >&2
for f in render.cu geometry.hpp transfer.cuh; do cmp "../../deploy/rtx4090/$f" "$base/$f"; done
(cd "$base"; sha256sum -c SHA256SUMS >&2)
nvcc -arch=sm_89 --fmad=false -std=c++17 -O3 stages.cu -o "$out/stages"
for ds in R1 R2; do "$out/stages" "$base" "$ds" > "$out/$ds.csv"; done
