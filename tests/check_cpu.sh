#!/usr/bin/env bash
# CPU-only constructors and counterexamples. Keep all generated files local to the test.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
unset PYTHONOPTIMIZE
g++ -O2 -std=c++17 -I src/renderer tests/tile_case.cpp -o "$work/tile_case"
"$work/tile_case"
python3 -B experiments/validation.py check
python3 -B analysis/baselines/major_plans.py
python3 -B analysis/baselines/revision_exhaustive.py
python3 -B analysis/diagnostics/verify_counts.py > "$work/partitions.csv"
cmp "$work/partitions.csv" results/tables/diagnostics/E2分区核对.csv
