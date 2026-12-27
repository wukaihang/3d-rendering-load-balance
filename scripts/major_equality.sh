#!/usr/bin/env bash
# This batch synthesizes every input. An existing directory suffices for $1.
set -euo pipefail
cd "$(dirname "$0")/.."
major_input_kind=synthetic
source scripts/major_common.sh
compile equivalence src/reset/major_equivalence.cu
PARALLEL_LISTS=1 "$w/equivalence" "$out" > "$out/equivalence.log" 2>&1
finish
