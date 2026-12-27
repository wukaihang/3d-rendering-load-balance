#!/usr/bin/env bash
# Run all experiment groups with the current renderer.
set -euo pipefail
cd "$(dirname "$0")/.."
models=$(realpath "$1")
out=$(realpath -m "$2")
[[ ! -e "$out" ]] || { echo "Choose a new results directory" >&2; exit 1; }
bash scripts/revision.sh "$models" "$out"
gzip -n "$out"/*.rgba
bash scripts/revision_parallel.sh "$models" "$out"
bash scripts/revision_tiles.sh "$models" "$out"
bash scripts/revision_cold.sh "$models" "$out"
bash scripts/revision_checks.sh "$models" "$out"
python3 src/reset/revision_layers.py "$models" "$out"
python3 src/reset/revision_exhaustive.py >"$out/exhaustive.txt"
python3 src/reset/revision_stats.py "$out"
