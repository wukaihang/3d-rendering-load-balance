#!/usr/bin/env bash
# Same projected candidates, different clipping normals. Every frame has an edit.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
python3 src/reset/major_cases.py "$w" normals
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
LIST_DIAG="$out/normals" PREFIX_DIAG="$w/prefix.csv" measure normals cells.bin "$w/normals.csv" \
    "$w/normals.txt" 6 final finalC list sorted sortedH top4HC
gzip -nc "$w/prefix.csv" > "$out/prefix.csv.gz"
finish
