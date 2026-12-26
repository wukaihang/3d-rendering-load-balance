#!/usr/bin/env bash
set -euo pipefail
w=$1
out=$2
for model in cells tile extra; do
    flags=(-DCONTROLS)
    if [[ $model != cells ]]; then flags+=(-DTERRAIN); fi
    if [[ $model == extra ]]; then flags+=(-DEXTRA); fi
    nvcc -O3 -arch=sm_89 -std=c++17 --fmad=false -DREGIS_CULL "${flags[@]}" -Isrc/renderer src/reset/whole.cu -o "$w/control_$model"
    "$w/control_$model" "$w/$model.bin" data/交互状态序列.csv | gzip > "$out/control_$model.csv.gz"
done
