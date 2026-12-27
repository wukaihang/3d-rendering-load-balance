#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile bench src/reset/coord.cu -DSTABLE_LAYOUT
# Identical canonical gold input, physical order and mapping only differ in timed arms.
for pi in row layer; do
    if [[ $pi == layer ]]; then export LAYERS=1; else unset LAYERS; fi
    measure "$pi" cells.bin results/revision/trace.csv results/revision/space.txt 6 V incV final
done
finish
