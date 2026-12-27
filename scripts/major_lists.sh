#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile edges src/reset/revision_edges.cu
"$w/edges" sorted > "$out/edges.txt" 2>&1
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
LIST_DIAG="$out/parallel" measure parallel cells.bin results/revision/parallel/trace.csv \
    results/revision/parallel/cases.txt 5 V final list sorted
finish
