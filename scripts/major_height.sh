#!/usr/bin/env bash
# Apply the same height bound to the exact sorted baseline, including its
# extra build pass. With a third argument, run new views using locked predictions.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# == 3 ]]; then forecast=$(realpath "$3"); fi
major_test_kind=height
source scripts/major_common.sh
if [[ $# == 3 ]]; then
    printf 'bash %q %q %q %q\n' "$0" "$models" "$out" "$forecast" > "$out/command.txt"
    cp "$forecast" "$out/forecast.csv"
    python3 src/reset/major_cases.py "$w" height
    (cd "$out" && sha256sum forecast.csv > forecast.sha256 && date -u +%FT%TZ > forecast.utc)
    tag=height
    trace="$w/height.csv"
    cases="$w/height.txt"
else
    compile edges src/reset/revision_edges.cu
    "$w/edges" sortedH > "$out/sortedH.edges.txt" 2>&1
    tag=parallel
    trace=results/revision/parallel/trace.csv
    cases=results/revision/parallel/cases.txt
fi
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
LIST_DIAG="$out/$tag" PREFIX_DIAG="$w/prefix.csv" measure "$tag" cells.bin "$trace" "$cases" 6 \
    final finalC list sorted sortedH top4HC
gzip -nc "$w/prefix.csv" > "$out/prefix.csv.gz"
finish
