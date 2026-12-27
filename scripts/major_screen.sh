#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
python3 src/reset/major_cases.py "$w" screen
export PARALLEL_LISTS=1
for res in hd uhd; do
    if [[ $res == hd ]]; then width=1920; height=1080; else width=3840; height=2160; fi
    compile bench src/reset/coord.cu -DSCREEN_W=$width -DSCREEN_H=$height
    LIST_DIAG="$out/$res" measure "$res" cells.bin "$w/screen.csv" "$w/screen.txt" 5 V incV final list sorted
done
finish
