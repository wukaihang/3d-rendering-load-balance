#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
models=$1
out=${2:-results/revision}/tiles
mkdir "$out"
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
sha256sum src/reset/{coord.cu,whole.cu,pack.cuh,whole.cuh,revision.cuh,incremental.cuh,affected.cuh} src/renderer/*{hpp,cuh} scripts/revision_tiles.sh > "$out/sources.sha256"
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer src/reset/coord.cu -o "$w/bench"
python3 - "$out" <<'PY'
import csv, sys, math
from pathlib import Path
out=Path(sys.argv[1])
states=["","H1","H1|F30","H1|F30|F38","F30|F38|M1","M1"]
with (out/"trace.csv").open("w") as f, (out/"cases.txt").open("w") as cases:
    w=csv.writer(f,lineterminator="\n")
    for name,length,zoom in [("map",60,2),("tiny",60,1),("moving",240,4)]+[
            (f"reverse_{d}_{phase}",180,1) for d in (30,5,1) for phase in range(6)]:
        print(name,zoom,length,file=cases)
        for i in range(length):
            az,el,cut,state=213,42,.59+.23*math.sin(2*math.pi*i/60),states[i//5%6]
            move=not i
            if name=="tiny":
                cut=.59+i*.00001
                state=""
            elif name=="moving":
                az+=min(119,i)*3
                move=i<120
            elif name.startswith("reverse"):
                _,period,phase=name.split("_")
                az,el=[(171,22),(305,48),(60,76)][i//60]
                state=states[(int(phase)-i//int(period))%6]
                cut=.59+.23*math.sin(2*math.pi*(i+13+7*(i//60))/60)
                move=i%60==0
            w.writerow([name,"W6",i,0,i,"new_view" if move else "edit",az,el,"1|2|0.2",cut,state,0,0])
PY
echo 'trace,method,frame,snapshot_ms' > "$out/copy.csv"
MAPS="$out" SNAPSHOT="$out/copy.csv" DETAILS="$w/details" CONTINUOUS="$out/tiles.wall" \
    "$w/bench" "$models/cells.bin" "$out/trace.csv" "$out/cases.txt" 5 1 V final tiles incV | gzip -n >"$out/tiles.csv.gz"
gzip -nc "$w/details" >"$out/tiles.audit.gz"
