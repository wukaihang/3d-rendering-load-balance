#!/usr/bin/env bash
# Exploratory response to the high background recovery count. Compare the
# height test and work compaction independently, including compacted final.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/major_common.sh
compile edges src/reset/revision_edges.cu
for arm in top4H top4C top4HC finalC; do
    "$w/edges" "$arm" > "$out/$arm.edges.txt" 2>&1
done
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
arms=(final finalC list sorted top4 top4H top4C top4HC)
PREFIX_DIAG="$w/prefix.csv" measure parallel cells.bin results/revision/parallel/trace.csv \
    results/revision/parallel/cases.txt 8 "${arms[@]}"
gzip -nc "$w/prefix.csv" > "$out/prefix.csv.gz"
finish
