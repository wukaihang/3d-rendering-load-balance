#!/usr/bin/env bash
# V3. Real GPU runs use nvcc, the host modes are explicitly tagged.
set -euo pipefail
cd "$(dirname "$0")"
kind=${1:-cache}
ds=${2:-R1}
tr=${3:-W6}
n=${4:-24}
mode=${5:-check}
target=${BACKEND:-cuda}
sz=${TILE:-32}
w=${WIDTH:-1920}
h=${HEIGHT:-1080}
pathmode=${TRANSPORT:-auto}
arch=${ARCH:-sm_89}
reps=${REPS:-5}
data=${DATA:-data}
csv=${TRACE_FILE:-trace.csv}
if [[ ! -f "$csv" ]]; then csv=../../outputs/geo-matrix-20261222/交互状态序列.csv;fi
[[ -f "$csv" && "$ds" =~ ^R[12]$ && "$tr" =~ ^W[12567]$ && "$n" =~ ^[1-9][0-9]{0,2}$ && $n -le 600 ]] || exit 1
[[ "$target" =~ ^(cuda|cpu)$ && "$kind" =~ ^(cache|switch|feedback)$ && "$sz" =~ ^(8|16|32|64)$ ]] || exit 1
[[ "$reps" =~ ^[1-9][0-9]?$ && $reps -le 50 ]] || exit 1
if [[ "$kind" == feedback && "${ZOOM:-1}" != 1 ]];then echo "feedback needs ZOOM=1" >&2;exit 1;fi
[[ "$mode" =~ ^(check|time)$ && "$pathmode" =~ ^(auto|host)$ && "$arch" =~ ^sm_[0-9]+$ ]] || exit 1
if [[ "$kind" == switch && ("$tr" != W7 || "${ZOOM:-1}" != 1) ]];then echo "switch needs W7 and ZOOM=1" >&2;exit 1;fi
if [[ "$ds" == R1 && ! -s "$data/R1/M.ts" ]] || [[ "$ds" == R2 && (! -s "$data/R2/F.ts" || ! -s "$data/R2/H.ts") ]];then python3 prepare.py "$ds" --data "$data";fi
out="results/$(date -u +%Y%m%dT%H%M%SZ)_${target}_${kind}_${ds}_${tr}_${mode}_$$"
mkdir -p results
mkdir "$out"
echo "OUTPUT $out"
exec 2> >(tee -a "$out/log.txt" >&2)
{
  echo "$kind $ds $tr $n $mode backend=$target arch=$arch tile=$sz w=$w h=$h transport=$pathmode reps=$reps zoom=${ZOOM:-1}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
  python3 -V
  if [[ "$target" == cuda ]];then
    command -v nvcc >/dev/null || { echo "Missing nvcc. Select a CUDA 12.x devel image." >&2;exit 2; }
    nvcc --version
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,memory.free --format=csv || true
    nvidia-smi topo -m || true
  fi
} | tee "$out/system.txt"
if [[ "$target" == cuda ]];then
  nvcc --list-gpu-code | grep -Fx "$arch" >/dev/null || { echo "nvcc lacks $arch" >&2;exit 2; }
  nvcc -O3 -std=c++17 -arch="$arch" --fmad=false -DTILE="$sz" "$kind.cu" -o "$out/test"
else
  "${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -DTILE="$sz" -x c++ "$kind.cu" -o "$out/test"
fi
if [[ "$kind" == feedback ]]; then
  if [[ "$mode" == check ]];then reps=0;fi
  "$out/test" "$data" "$ds" "$csv" "$tr" "$n" "$w" "$h" "$reps" "$out" "$pathmode"
elif [[ "$kind" == switch ]]; then
  args=("$data" "$ds" "$csv" "$w" "$h" "$n" "$reps" "$out" "$pathmode")
  "$out/test" "${args[@]}" fit
  python3 policy.py fit "$out"
  "$out/test" "${args[@]}" check
  if [[ "$mode" == time ]];then
    "$out/test" "${args[@]}" time
    python3 policy.py score "$out"
  fi
else
  part=${PART:--}
  if [[ "$part" != - ]];then cp "$part" "$out/owner.part";part="$out/owner.part";fi
  for method in ${METHODS:-H1 C0 C1};do
    [[ "$method" =~ ^(H1|C0|Cfast|C1)$ ]] || exit 1
    "$out/test" "$data" "$ds" "$csv" "$tr" "$n" "$w" "$h" "$part" "$method" "$mode" "$out/$method" "$pathmode" >"$out/$method.csv"
  done
  python3 report.py "$out" | tee "$out/summary.txt"
fi
echo "OUTPUT $out"
