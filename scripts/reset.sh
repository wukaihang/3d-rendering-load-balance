#!/usr/bin/env bash
# Default: verify archived measurements and regenerate statistics into a new directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=${2:-$(mktemp -d)}
mkdir -p "$out"
echo "Report directory $out"
if [[ -n $(find "$out" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "Use a new directory to keep the archived observations intact." >&2
    exit 1
fi
case ${1:-stats} in
  stats)
    cp results/reset/{cells,tile,extra,control_cells,control_tile,control_extra}.csv.gz "$out/"
    cp results/reset/{hot,edge,matched,full,lower}_{blocks,calibration,requests,copies,plans,runs}.csv.gz "$out/"
    ;;
  measure)
    bash scripts/reset_env.sh "$out"
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    python3 src/reset/models.py
    python3 src/reset/regis.py "$work"
    bash scripts/check_cpu.sh
    bash scripts/reset_render.sh "$work" "$out"
    bash scripts/reset_extra.sh "$work" "$out"
    bash scripts/reset_controls.sh "$work" "$out"
    nvcc -O3 -std=c++17 --fmad=false -arch=sm_89 -Isrc/renderer -Xcompiler -fPIC --shared src/reset/service.cu -o "$work/service.so"
    for scenario in hot edge matched full lower; do
        python3 src/reset/replay.py "$work" "$out" "$scenario"
        gzip -f "$out"/"$scenario"_{blocks,calibration,requests,copies,plans,runs}.csv
    done
    ;;
  *) echo "usage: bash scripts/reset.sh [stats|measure] [new directory]" >&2; exit 1;;
esac
python3 src/reset/report.py "$out" scan matched sweep
python3 src/reset/joint.py "$out"
