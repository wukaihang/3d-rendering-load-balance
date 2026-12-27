#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
models=$1
out=${2:-results/revision}
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
for target in edges probe; do
    nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer "src/reset/revision_$target.cu" -o "$w/$target"
done
"$w/edges" > "$out/edges.txt"
echo 'method,cards,gpu,bytes,csr_bytes' > "$out/memory.csv"
for n in 1 2 4; do
    for m in V final incV list; do
        if [[ $n == 1 && $m == incV || $n != 4 && $m == list ]]; then continue; fi
        "$w/probe" "$models/cells.bin" "$m" "$n" "$out/trace.csv" "$out/dwell.txt" >> "$out/memory.csv"
    done
done
echo 'trace,frame,eligible,admitted' > "$out/admissions.csv"
"$w/probe" "$models/cells.bin" admissions 1 "$out/trace.csv" "$out/balance.txt" >> "$out/admissions.csv"
