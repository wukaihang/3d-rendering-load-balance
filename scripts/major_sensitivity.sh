#!/usr/bin/env bash
# Vary one parameter at a time. The 32-lane packet format stays fixed.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
python3 src/reset/major_cases.py "$w" representative
for pair in 32:128 8:128 16:128 64:128 32:32 32:64 32:256; do
    tile=${pair%:*}
    cluster=${pair#*:}
    tag="t${tile}c${cluster}"
    compile "$tag" src/reset/coord.cu -DTILE_SIDE="$tile" -DCLUSTER="$cluster"
    ln -sfn "$tag" "$w/bench"
    measure "$tag" cells.bin "$w/representative.csv" "$w/representative.txt" 5 V final
done
finish
