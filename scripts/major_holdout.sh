#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
forecast=$(realpath "${3:?precomputed forecast.csv required}")
source scripts/major_common.sh
printf 'bash %q %q %q %q\n' "$0" "$models" "$out" "$forecast" > "$out/command.txt"
cp "$forecast" "$out/forecast.csv"
python3 src/reset/major_cases.py "$w" holdout
(cd "$out" && sha256sum forecast.csv > forecast.sha256 && date -u +%FT%TZ > forecast.utc)
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
LIST_DIAG="$out/held" measure held cells.bin "$w/holdout.csv" "$w/holdout.txt" 5 V final list sorted
finish
