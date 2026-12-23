#!/usr/bin/env bash
# 第三、四章完整主实验（R1 + R2，六类脚本，1080p/540p）。
# 不做消融与对比实验。用法：bash scripts/run_main.sh [out_dir]
set -euo pipefail
cd "$(dirname "$0")/.."   # project root

out="${1:-results}"
mkdir -p "$out"
log="$out/run.log"
exec > >(tee "$log") 2>&1
echo "=== 主实验 $(date -u) ==="
echo "out=$out"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv

# 1) 编译第三章会话渲染器
bin="$out/render_session"
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -I src/renderer \
  src/common/render_session.cu -o "$bin"

# 2) 渲染 R1 + R2 全部六类脚本、1080p + 540p
render="$out/render"
mkdir -p "$render"
for ds in R1 R2; do
  echo "=== render $ds ==="
  DATASETS="$ds" "$bin" data data/交互状态序列.csv "$render" \
    > "$render/$ds.render.csv"
done

# 3) 第三章分析（预渲染判定 + 更新层 + 端到端）
echo "=== ch3 analysis ==="
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m src.chapter3.run "$render" "$out/ch3"

# 4) 第四章分析（容量模型 + 收益条件 + 在线分片）
echo "=== ch4 analysis ==="
PYTHONDONTWRITEBYTECODE=1 python3 -m src.chapter4.run . "$out/ch4"

# 5) 清理中间 RGBA（保留摘要/CSV，节省磁盘）
echo "=== cleanup intermediate rgba ==="
find "$render" -name '*.rgba' -delete

echo "=== DONE $out ==="
ls -la "$out"
