#!/usr/bin/env bash
# Independent region and grid, with exactly the same kernels and held-out traces.
set -euo pipefail
cd "$(dirname "$0")/.."
train=$(realpath "${3:?finished m5 folder required}")
major_input_kind=geomol
source scripts/major_common.sh
printf 'bash %q %q %q %q\n' "$0" "$models" "$out" "$train" > "$out/command.txt"
(cd "$train" && sha256sum -c forecast.sha256)
cp "$train/forecast.csv" "$out/forecast.csv"
(cd "$out" && sha256sum forecast.csv > forecast.sha256 && date -u +%FT%TZ > forecast.utc)
compile bench src/reset/coord.cu
export PARALLEL_LISTS=1
measure fresh cells.bin results/coord/trace.csv results/coord/fresh.txt 10 V incV fullID K11 final
LIST_DIAG="$out/geo" PREFIX_DIAG="$w/geo.prefix" measure geo cells.bin "$train/held.trace.csv" \
    "$train/held.cases.txt" 6 V final list sorted finalC top4HC
gzip -nc "$w/geo.prefix" > "$out/prefix.csv.gz"
finish
