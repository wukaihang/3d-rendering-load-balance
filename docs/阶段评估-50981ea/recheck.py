"""阶段评估后的实验复核程序（无 GPU 可运行部分）。

验证两类内容：

  * 第三章评价指标已去伪：``determine`` 的误复用按像素真值计算（不再同义反复）、
    ``update_layer``/``compare`` 的失败率/保持率按"基础流解码 + 版本化补丁合成"后实测。
  * 第四章仿真已修正：三卡容量预算从真实驻留推导（21 块），在线算法在负载变化
    （热点移动/同步恢复/相位切换/租户离开）下优于静态 heat 分片。

用法：``python3 docs/阶段评估-50981ea/recheck.py``（在仓库根目录运行）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.chapter3 import determine, update_layer  # noqa: E402
from src.chapter3.update_layer import EventStats, summarize  # noqa: E402
from src.chapter4 import baselines, capacity, workpoint  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"{'PASS' if ok else 'FAIL'}: {name} {detail}")
    if not ok:
        FAILURES.append(name)


def ch3_ground_truth_false_reuse():
    """determine._tile_changed must reflect actual pixel changes."""
    truth = np.zeros((2, 64, 64, 4), dtype=np.uint8)
    truth[1, 10, 10, 0] = 255   # tile (0,0)
    truth[1, 50, 50, 1] = 128   # tile (1,1)
    gt = determine._tile_changed(truth, 1, 2, 2)
    check("3-1 图块级真值变化", gt.tolist() == [[True, False], [False, True]],
          f"got {gt.tolist()}")


def ch3_update_layer_computed():
    """failure_rate_after is computed from composited rows, not hardcoded."""
    rows = [
        EventStats("R1", "W1", 1, 0, 100, 10, 0, 1000, 2),
        EventStats("R1", "W1", 2, 0, 100, 20, 5, 2000, 4),
    ]
    s = summarize(rows, 5000, "420")
    check("3-2 失败率按合成后实测",
          abs(s["failure_rate_base"] - 0.15) < 1e-9 and abs(s["failure_rate_after"] - 0.025) < 1e-9,
          f"base={s['failure_rate_base']} after={s['failure_rate_after']}")


def ch4_capacity_three_card():
    rows = capacity.load_rows(REPO / "data/m00")
    cal = capacity.calibrate(rows)
    assert capacity.default_budget(3, 8, "wide") == 21, capacity.default_budget(3, 8, "wide")
    r = capacity.capacity(cal, 8, 60, 3, "wide", None)
    # 修复前：预算 19 块 -> 156.5ms/2 达标；修复后：8/8 达标且贴近真机 8.27ms
    check("4-1 三卡 wide 预算修正",
          r["pass_tenants"] == 8 and r["worst_p95_ms"] < 12.0,
          f"worst_p95={r['worst_p95_ms']} pass={r['pass_tenants']}/8 (实测 8.27ms)")


def ch4_online_beats_static():
    cal = capacity.calibrate(capacity.load_rows(REPO / "data/m00"))
    tr = workpoint.trace(12, 224, xor=True)
    for r in baselines.reconfiguration(tr, cal):
        check(f"4-3 重配置 {r['scenario']} 在线优于静态",
              r["online_worst_p95_ms"] < r["static_worst_p95_ms"],
              f"static={r['static_worst_p95_ms']} online={r['online_worst_p95_ms']}")
    # steady-state: online must not do worse than the best static sharding
    comp = {r["scheme"]: r for r in baselines.compare(tr, cal, xor=True)}
    check("4-3 稳态在线不劣于等分",
          comp["online"]["worst_p95_ms"] <= comp["equal"]["worst_p95_ms"] + 1e-6,
          f"online={comp['online']['worst_p95_ms']} equal={comp['equal']['worst_p95_ms']}")
    # steady-state hard work point: shared hotspot, online >> static
    m = baselines.shared_hotspot_compare(cal, hot_tenants=6, seeds=20)
    check("4-3 共享热点在线显著优于等分",
          m["online"] < 0.5 * m["equal"],
          f"equal={m['equal']} online={m['online']}")


def main():
    ch3_ground_truth_false_reuse()
    ch3_update_layer_computed()
    ch4_capacity_three_card()
    ch4_online_beats_static()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES: {FAILURES}")
        raise SystemExit(1)
    print("\nRECHECK OK")


if __name__ == "__main__":
    main()
