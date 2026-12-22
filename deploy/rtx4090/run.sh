#!/usr/bin/env bash
# Executes one pilot, not the complete thesis matrix.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-check}
ds=${2:-R1}
trace=${3:-W5}
count=${4:-8}
transport=${TRANSPORT:-auto}
arch=${ARCH:-sm_89}
case "$mode" in probe|cpu|check|time|graph) ;; *) echo "Use: bash run.sh probe|cpu|check|time|graph [R1|R2] [W1|W2|W5] [1..600]" >&2; exit 1 ;; esac
case "$ds" in R1|R2) ;; *) echo "R1 or R2 required" >&2; exit 1 ;; esac
case "$trace" in W1|W2|W5|W6|W7|demo) ;; *) echo "W1, W2, W5, W6, W7, demo supported" >&2; exit 1 ;; esac
case "$transport" in auto|host) ;; *) echo "TRANSPORT=auto or host" >&2; exit 1 ;; esac
[[ "$count" =~ ^[1-9][0-9]{0,2}$ ]] && (( count <= 600 )) || exit 1
[[ "$arch" =~ ^sm_[0-9]+$ ]] || exit 1
out="results/$(date -u +%Y%m%dT%H%M%SZ)_$mode"_"$ds"_"$trace"_$$
mkdir -p results
mkdir "$out"
echo "OUTPUT $out"
exec 2> >(tee -a "$out/log.txt" >&2)
{
  uname -srm
  printf '%s\n' "mode=$mode dataset=$ds trace=$trace frames=$count transport=$transport ARCH=$arch"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} ZOOM=${ZOOM:-1}"
  python3 -V
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,memory.total,memory.free --format=csv || true
    nvidia-smi topo -m || true
  fi
} | tee "$out/system.txt"
if [[ "$mode" == probe || "$mode" == check || "$mode" == time ]]; then
  command -v nvcc >/dev/null || { echo "nvcc absent. Select a CUDA 12.x devel image, not runtime." >&2; exit 2; }
  nvcc --version | tee -a "$out/system.txt"
  nvcc --list-gpu-code | grep -Fx "$arch" >/dev/null || { echo "nvcc does not support $arch. Select a CUDA toolkit matching RTX 4090 sm_89." >&2; exit 2; }
  if [[ "$mode" == probe ]]; then
    nvcc -O3 -std=c++17 -arch="$arch" probe.cu -o "$out/probe"
    if [[ "$transport" == host ]]; then "$out/probe" host > "$out/links.csv"; else "$out/probe" > "$out/links.csv"; fi
    cat "$out/links.csv"
    exit 0
  fi
  nvcc -O3 -std=c++17 -arch="$arch" --fmad=false render.cu -o "$out/render"
else
  "${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -x c++ render.cu -o "$out/render"
fi
data=${DATA:-data}
csv=${TRACE_FILE:-trace.csv}
if [[ ! -f "$csv" && -f ../../outputs/geo-matrix-20261222/交互状态序列.csv ]]; then
  csv=../../outputs/geo-matrix-20261222/交互状态序列.csv
fi
[[ -f "$csv" ]] || { echo "Use packaged trace.csv or set TRACE_FILE to an absolute path" >&2; exit 1; }
marker=M
if [[ "$ds" == R2 ]]; then marker=F; fi
if [[ ! -f "$data/$ds/$marker.ts" || ( "$ds" == R2 && ! -f "$data/R2/H.ts" ) ]]; then
  python3 prepare.py "$ds" --data "$data"
fi
width=${WIDTH:-1920}
height=${HEIGHT:-1080}
args=("$data" "$ds" "$csv" "$trace" "$count" "$width" "$height")
if [[ "$mode" == graph ]]; then
  "$out/render" "${args[@]}" 4 1 - graph "$out/tiles" auto
  echo "Graph $out/tiles.hgr"
  exit 0
fi
pass=check
if [[ "$mode" == time ]]; then pass=time; fi
part=${PART:-}
if [[ -z "$part" && "$trace" == W5 && "$width" == 1920 && "$height" == 1080 && "${ZOOM:-1}" == 1 && -f "partitions/$ds.part" ]]; then
  part="partitions/$ds.part"
fi
if [[ -n "$part" ]]; then cp "$part" "$out/owners.part"; fi
for variant in ${VARIANTS:-single dual data4 island22 screen4 km1}; do
  file=-
  case "$variant" in
    single) g=1; bands=1 ;;
    dual) g=2; bands=1 ;;
    data4) g=4; bands=1 ;;
    island22) g=4; bands=2 ;;
    screen4) g=4; bands=4 ;;
    km1)
      if [[ -z "$part" ]]; then echo "km1 skipped, no matching partition. Use graph + partition.py + PART." >&2; continue; fi
      g=4; bands=1; file="$out/owners.part" ;;
    *) echo "Unknown variant $variant" >&2; exit 1 ;;
  esac
  echo "$variant" >&2
  "$out/render" "${args[@]}" "$g" "$bands" "$file" "$pass" "$out/$variant" "$transport" >"$out/$variant.csv"
done
python3 report.py "$out" | tee "$out/summary.txt"
echo "OUTPUT $out"
