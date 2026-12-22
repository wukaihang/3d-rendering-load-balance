#!/bin/bash
set -euo pipefail
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
cd "$(dirname "$0")"
exec 2> "$out/bisect.log"
nvcc -arch=sm_89 --fmad=false -std=c++17 -O3 -DTILE=32 -DBISECT scale.cu -o "$out/bisect"
"$out/bisect" "$base" 1 > "$out/bisect.csv"
