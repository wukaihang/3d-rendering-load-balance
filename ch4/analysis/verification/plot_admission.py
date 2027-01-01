"""Publication figure for admission, service coverage and matched latency."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "verification"))

from joint_replay import DATA, HERE, PERIOD, read
from matplotlib import font_manager
from stream_replay import COUNT, LIFETIME, MODES, SEEDS

INK = "#263e57"
GREEN = "#007669"
ORANGE = "#ad471f"


def draw(font, folder):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=font).get_name(),
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9cafbe",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.hashsalt": "ch4-admission",
        }
    )
    rows = read(DATA / "stream-replay/summary.csv")
    results = {(int(r["seed"]), r["mode"]): r for r in rows}
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.65))
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae3ec", lw=0.7)
    for offset, metric, denominator, marker, color, label in [
        (-0.22, "admitted", COUNT, "s", INK, "接纳人数 / 申请人数"),
        (0, "on_time", COUNT * LIFETIME, "o", GREEN, "按时帧数 / 全部需求帧数"),
        (0.22, "passed_users", COUNT, "D", ORANGE, "达标人数 / 申请人数"),
    ]:
        rates = [
            100
            * sum(int(results[s, mode][metric]) for s in SEEDS)
            / (denominator * len(SEEDS))
            for mode in MODES
        ]
        x = [i + offset for i in range(len(rates))]
        left.plot(x, rates, color=color, marker=marker, ls="none", ms=5, label=label)
    left.axvline(1.5, color="#a6b6c4", lw=0.85)
    left.set_xticks(range(4), ["按需复制", "表池 17", "按需复制", "表池 16"])
    left.set_xlim(-0.49, 3.49)
    left.set_ylim(40, 100)
    left.set_yticks(range(40, 101, 10))
    left.set_ylabel("占比（%）")
    for x, label in [(0.25, "各自准入"), (0.75, "同一名单")]:
        left.text(x, -0.17, label, ha="center", transform=left.transAxes, size=9)
    left.set_title("（a）计入拒绝需求后的服务比例", size=11, pad=10)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        handlelength=1,
        columnspacing=2.3,
    )
    x = list(range(1, len(SEEDS) + 1))
    copies = [float(results[s, "warm16"]["p99_ms"]) for s in SEEDS]
    pool = [float(results[s, "pool16"]["p99_ms"]) for s in SEEDS]
    right.vlines(x, copies, pool, color="#afbdc8", lw=1.2)
    right.plot(x, copies, "D", color=ORANGE, ms=4, label="按需复制")
    right.plot(x, pool, "o", color=GREEN, ms=4, label="表池 16")
    right.axhline(PERIOD, color=INK, ls=(0, (4, 4)), lw=1, label="帧时限")
    right.set_ylim(bottom=0, top=max(max(copies), max(pool), PERIOD) * 1.32)
    right.set_xticks([1, 5, 10, 15, 20])
    right.legend(
        loc="upper center",
        frameon=False,
        ncol=3,
        columnspacing=1.1,
        handlelength=1.3,
        fontsize=8.5,
    )
    right.set_ylabel("响应时间 P99（ms）")
    right.set_xlabel("配对种子序号", labelpad=5)
    right.set_title("（b）同一接纳名单下的尾延迟", size=11, pad=10)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.78, wspace=0.3)
    for ext, metadata in [("png", {"Software": "Chapter 4"}), ("svg", {"Date": None})]:
        fig.savefig(folder / f"持续到达与表池准入.{ext}", dpi=260, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=HERE.parents[1] / "paper" / "figures")
    args = cli.parse_args()
    draw(args.font, args.out)
