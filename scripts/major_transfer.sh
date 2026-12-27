#!/usr/bin/env bash
# Evaluate the already frozen forecasts on a second grid. No fitting.
set -euo pipefail
cd "$(dirname "$0")/.."
train=$(realpath "${3:?directory of finished holdout batch}")
source scripts/major_common.sh
printf 'bash %q %q %q %q\n' "$0" "$models" "$out" "$train" > "$out/command.txt"
(cd "$train" && sha256sum -c forecast.sha256)
cp "$train/forecast.csv" "$out/forecast.csv"
(cd "$out" && sha256sum forecast.csv > forecast.sha256 && date -u +%FT%TZ > forecast.utc)
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
LIST_DIAG="$out/transfer" measure transfer dgm/cells.bin "$train/held.trace.csv" "$train/held.cases.txt" 5 V final list sorted
finish
