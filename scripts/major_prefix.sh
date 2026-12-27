#!/usr/bin/env bash
# Identical to the parallel training traces and protocol. Bounded and complete
# caches get their own per-view construction inside the timer.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile edges src/reset/revision_edges.cu
for arm in top2 top4; do
    "$w/edges" "$arm" > "$out/$arm.edges.txt" 2>&1
done
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
PREFIX_DIAG="$w/prefix.csv" measure parallel cells.bin results/revision/parallel/trace.csv \
    results/revision/parallel/cases.txt 6 V final list sorted top2 top4
gzip -nc "$w/prefix.csv" > "$out/prefix.csv.gz"
finish
