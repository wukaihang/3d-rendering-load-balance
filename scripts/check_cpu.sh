#!/usr/bin/env bash
# 无 GPU 环境的可验证检查：C1 图块证书反例 + 第四章纯 Python 复算。
# 用法：bash scripts/check_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."   # project root

echo "=== 1) C1 图块证书反例（CPU 光栅，验证弱摘要不足、C1 正确）==="
g++ -O2 -std=c++17 -I src/renderer src/renderer/tile_case.cpp -o /tmp/tile_case
/tmp/tile_case

echo
echo "=== 2) 第四章容量模型 + 在线算法复算（纯 Python）==="
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m src.chapter4.run . /tmp/ch4_cpu

echo
echo "=== 关键断言 ==="
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from pathlib import Path
from src.chapter4 import capacity
rows = capacity.load_rows(Path('data/m00'))
cal = capacity.calibrate(rows)
r = capacity.capacity(cal, 8, 60, 3, 'wide', None)
assert r['pass_tenants'] == 8 and r['worst_p95_ms'] < 12.0, r
print(f"3卡 wide: worst_p95={r['worst_p95_ms']:.2f}ms pass={r['pass_tenants']}/8  (修复前为 156.5ms/2)")
print("check_cpu OK")
PY
