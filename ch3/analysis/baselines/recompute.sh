#!/usr/bin/env bash
# Run at any working directory. A missing output argument creates a new temp root.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C.UTF-8
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ $# -eq 0 ]]; then
    out="$(mktemp -d)/tables"
else
    out=$(realpath -m "$1")
fi
[[ ! -e $out ]] || { echo "Choose a new reduction directory: $out" >&2; exit 1; }
python3 analysis/baselines/major_archive.py
python3 analysis/baselines/major_recompute.py "$out"
printf 'CPU recomputation verified in %s\n' "$out"
