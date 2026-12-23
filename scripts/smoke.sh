#!/usr/bin/env bash
# 第三、四章实验代码冒烟测试（最小范围）。
set -euo pipefail
cd "$(dirname "$0")/.."   # project root

out=$(mktemp -d /tmp/smoke.XXXXXX)
echo "render output: $out"

# 1) 编译第三章会话渲染器
nvcc -O3 -std=c++17 -arch=sm_89 --fmad=false -I src/renderer \
  src/common/render_session.cu -o "$out/render"

# 2) 渲染 R1 的 W1/W2/Motion（1080p + 540p）作为最小范围
DATASETS=R1 SCRIPTS=W1,W2,Motion WIDTHS=960,1920 \
  "$out/render" data data/交互状态序列.csv "$out" > "$out/render.csv"

# 3) 校验（含 3-1 零误判、3-2 失败率归零、4-x 相变与 XOR 对齐）
PYTHONDONTWRITEBYTECODE=1 python3 -m src.smoke "$out"

echo "SMOKE OK -> $out"
