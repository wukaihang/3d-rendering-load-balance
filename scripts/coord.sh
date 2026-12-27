#!/usr/bin/env bash
# Chapter 3. Replay frozen schedules and run all ablations with the same executable.
set -euo pipefail
cd "$(dirname "$0")/.."
src=results/coord
out=${2:-$(mktemp -d)}
mkdir -p "$out"
echo "$out"
case ${1:-stats} in
    stats) exec python3 src/reset/coord_stats.py "$src" "$out" ;;
    measure) ;;
    *) echo "usage: $0 stats|measure [output]" >&2; exit 1 ;;
esac
[[ -z $(ls -A "$out") ]] || { echo "Use an empty output directory" >&2; exit 1; }
w=$(mktemp -d)
trap 'rm -rf -- "$w"' EXIT
cp "$src"/*.txt "$src/trace.csv" "$out/"
bash scripts/reset_env.sh "$out"
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Isrc/renderer src/reset/coord.cu -o "$w/bench"
python3 src/reset/regis.py "$w"
curl -fsSL --retry 3 https://www.dinodata.nl/opendap/DGM/DGM.nc -o "$w/DGM.nc"
echo "53aad2b7216a5aef48899bd6689094110400ee35ae49f2bca4e7d72633cc166e  $w/DGM.nc" | sha256sum -c
mkdir "$w/dgm"
PYTHONPATH=src/reset python3 - "$w" <<'PY'
import sys
from pathlib import Path
from regis import export
root = Path(sys.argv[1])
export(root / "dgm", root / "DGM.nc", 35)
PY
while read -r -a fields; do
    batch=${fields[0]} model=${fields[1]} cases=${fields[2]} rounds=${fields[3]} copies=${fields[4]}
    methods=("${fields[@]:5}")
    path="$w/cells.bin"
    if [[ $model == dgm ]]; then path="$w/dgm/cells.bin"; fi
    "$w/bench" "$path" "$out/trace.csv" "$out/$cases.txt" "$rounds" "$copies" "${methods[@]}" |
        gzip > "$out/$batch.csv.gz"
done < "$out/plan.txt"
python3 src/reset/coord_stats.py "$out" "$out"
