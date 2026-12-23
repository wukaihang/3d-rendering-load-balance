#!/bin/bash
set -euo pipefail
data=$(realpath "${1:?data directory containing R1 and R2}")
cd "$(dirname "$0")"
repo=$(realpath "${2:-../..}")
out=$(mktemp -d)
echo "output: $out"
py=$(python3 -c 'import sys;print(sys.prefix)')
# Instrument a temporary copy of the exact host rasterizer to collect valid samples.
python3 - "$repo/deploy/rtx4090/geometry.hpp" "$out/collect.hpp" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
mark='        if constexpr(Certify){'
if s.count(mark)!=1:
    raise ValueError('geometry.hpp changed, check the collection hook')
Path(sys.argv[2]).write_text(s.replace(mark,'        collect(idx,key,h,tri.group);\n'+mark))
PY
g++ -std=c++17 -O3 -ffp-contract=off -I"$out" -I"$py/include" visibility.cpp -L"$py/lib" -Wl,-rpath,"$py/lib" -lz -o "$out/probe"
"$out/probe" "$data" "$repo/outputs/geo-matrix-20261222/交互状态序列.csv" > "$out/segments.csv"
