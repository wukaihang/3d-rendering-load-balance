#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
models=$(realpath "$1") # cells.bin and dgm/cells.bin from scripts/coord.sh
out=${2:-results/revision}
mkdir "$out"
bash scripts/reset_env.sh "$out"
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer src/reset/coord.cu -o "$w/bench"
sha256sum src/reset/{coord.cu,whole.cu,whole.cuh,incremental.cuh,revision.cuh,revision_cases.py,affected.cuh,pack.cuh} src/renderer/*{hpp,cuh} scripts/revision.sh "$models"/{,dgm/}cells.bin > "$out/sources.sha256"
python3 src/reset/revision_cases.py "$out"
run(){
    local batch=$1 cases=$2 data=$3 cards=$4
    shift 4
    DETAILS="$w/detail" CONTINUOUS="$out/$batch.wall" CARDS=$cards \
        "$w/bench" "$models/$data" "$(dirname "$cases")/trace.csv" "$cases" 5 1 "$@" | gzip -n >"$out/$batch.csv.gz"
    gzip -nc "$w/detail" >"$out/$batch.audit.gz"
}
arms=(incV matched dense sparse joint final copyID)
run regis results/coord/fresh.txt cells.bin 4 "${arms[@]}"
run dgm results/coord/cross.txt dgm/cells.bin 4 "${arms[@]}"
run dwell "$out/dwell.txt" cells.bin 4 V final list
DUMP="$out" run row "$out/space.txt" cells.bin 4 V incV final
LAYERS=1 run layer "$out/space.txt" cells.bin 4 V incV final
run two "$out/space.txt" cells.bin 2 V incV final
run one "$out/space.txt" cells.bin 1 V final
run balance "$out/balance.txt" cells.bin 4 V final
