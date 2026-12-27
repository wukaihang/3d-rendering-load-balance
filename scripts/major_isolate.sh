#!/usr/bin/env bash
# At a given camera change only the order of the same threshold set.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
python3 src/reset/major_cases.py "$w" isolate
compile bench src/reset/coord.cu
measure controlled cells.bin "$w/isolate.csv" "$w/isolate.txt" 10 V fullID incV K11 final
finish
