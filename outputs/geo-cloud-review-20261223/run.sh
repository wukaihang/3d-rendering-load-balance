#!/bin/bash
set -euo pipefail
data=$(realpath "${1:?model data directory}")
cd "$(dirname "$0")"
repo=$(realpath ../..)
out=$(mktemp -d)
echo "output: $out"
py=$(python3 -c 'import sys; print(sys.prefix)')
cp "$repo"/deploy/rtx4090/{transfer.cuh,render.cu} "$out"
python3 - "$repo/deploy/rtx4090/geometry.hpp" "$out/geometry.hpp" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
key='        if constexpr(Certify){'
assert s.count(key)==1
# Compile a separate probe. The unmasked reference uses the same source with a null mask.
s=s.replace(key,'''#ifdef __CUDA_ARCH__
        if(g_mask && g_mask[idx])continue;
#endif
'''+key)
Path(sys.argv[2]).write_text(s)
PY
nvcc -arch=sm_89 -O3 -std=c++17 --fmad=false -I"$out" -I"$py/include" probe.cu -L"$py/lib" -Xlinker -rpath -Xlinker "$py/lib" -lz -o "$out/probe"
"$out/probe" "$data" "$repo/outputs/geo-matrix-20261222/交互状态序列.csv" > "$out/frames.csv"
python3 summary.py "$out/frames.csv" > "$out/summary.csv"
cat "$out/summary.csv"
