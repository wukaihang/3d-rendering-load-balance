#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
models=$1
out=${2:-results/revision}/parallel
mkdir "$out"
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
sha256sum src/reset/{coord.cu,whole.cu,pack.cuh,whole.cuh,revision.cuh,incremental.cuh,affected.cuh} src/renderer/*{hpp,cuh} scripts/revision_parallel.sh > "$out/sources.sha256"
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer src/reset/coord.cu -o "$w/bench"
python3 - "$out" <<'PY'
import csv, sys, math
from pathlib import Path
out=Path(sys.argv[1])
states=["","H1","H1|F30","H1|F30|F38","F30|F38|M1","M1"]
with (out/"trace.csv").open("w") as f, (out/"cases.txt").open("w") as cases:
    w=csv.writer(f,lineterminator="\n")
    for zoom in (1,4):
        for d in (1,5,15,60,180):
            name=f"z{zoom}d{d}"
            print(name,zoom,360,file=cases)
            for i in range(360):
                view=i//d
                w.writerow([name,"W6",i,view,i%d,"edit" if i%d else "new_view",
                    213+37*(view%2),57,"1|2|0.2",.59+.23*math.sin(2*math.pi*i/60),
                    states[(i//5)%6],0,0])
PY
PARALLEL_LISTS=1 DETAILS="$w/details" CONTINUOUS="$out/parallel.wall" \
    "$w/bench" "$models/cells.bin" "$out/trace.csv" "$out/cases.txt" 5 1 V final list | gzip -n >"$out/parallel.csv.gz"
gzip -nc "$w/details" >"$out/parallel.audit.gz"
