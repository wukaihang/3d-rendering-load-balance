#!/bin/bash
set -euo pipefail
out=$(realpath -m "${1:?pass a fresh output directory}")
mkdir "$out"
cd "$(dirname "$0")"
exec > >(tee "$out/run.log") 2>&1
date -u
nvcc --version
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -Xcompiler -fPIC -shared -I.. blocks.cu -o "$out/blocks.so"
shift
python3 replay.py "$out" "$@"
date -u
