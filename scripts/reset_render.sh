#!/bin/bash
set -euo pipefail
w=$1
out=$2
python3 src/reset/tile.py "$w/tile.bin"
for model in cells tile; do
    flags=()
    if [[ $model == tile ]]; then flags=(-DTERRAIN); fi
    nvcc -O3 -arch=sm_89 -std=c++17 --fmad=false -DREGIS_CULL "${flags[@]}" -Isrc/renderer src/reset/whole.cu -o "$w/bench"
    "$w/bench" "$w/$model.bin" data/交互状态序列.csv | gzip > "$out/$model.csv.gz"
done
