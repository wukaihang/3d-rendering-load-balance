#!/bin/bash
set -euo pipefail
w=$1
out=$2
python3 src/reset/tile.py "$w/extra.bin" data/Plains/N35W099.hgt.gz
nvcc -O3 -arch=sm_89 -std=c++17 --fmad=false -DREGIS_CULL -DTERRAIN -DEXTRA -Isrc/renderer src/reset/whole.cu -o "$w/extra"
"$w/extra" "$w/extra.bin" data/交互状态序列.csv | gzip > "$out/extra.csv.gz"
