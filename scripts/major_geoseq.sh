#!/usr/bin/env bash
# Replicate all six GeoMol17 inputs in their original order. The archived
# GeoMol17 source snapshot was restored before adding this launcher.
set -euo pipefail
cd "$(dirname "$0")/.."
major_input_kind=geomol
source scripts/major_common.sh
python3 src/reset/major_cases.py "$w" screen
export PARALLEL_LISTS=1
compile bench src/reset/coord.cu -DSCREEN_W=1920 -DSCREEN_H=1080
LIST_DIAG="$out/hd" measure hd cells.bin "$w/screen.csv" "$w/screen.txt" 30 V final list listH sorted sortedH
finish
