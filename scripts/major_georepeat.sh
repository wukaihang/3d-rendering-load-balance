#!/usr/bin/env bash
# Independent descriptive replication. Same six arms, views and order rule as
# geoquery, one preselected cell where frame-sum and continuous medians disagree.
set -euo pipefail
cd "$(dirname "$0")/.."
major_input_kind=geomol
source scripts/major_common.sh
python3 src/reset/major_cases.py "$w" screen
grep '^s4d180,' "$w/screen.csv" > "$w/repeat.csv"
grep '^s4d180 ' "$w/screen.txt" > "$w/repeat.txt"
test "$(wc -l < "$w/repeat.csv")" -eq 180
export PARALLEL_LISTS=1
compile bench src/reset/coord.cu -DSCREEN_W=1920 -DSCREEN_H=1080
LIST_DIAG="$out/hd" measure hd cells.bin "$w/repeat.csv" "$w/repeat.txt" 30 V final list listH sorted sortedH
finish
