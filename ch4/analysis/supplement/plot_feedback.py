"""Plot long-run service time and the paired change in response tails."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import report
from matplotlib import font_manager
from replay import d, percentile

METHODS = (
    ("immediate", "仅段首", "#476594", "s"),
    ("rolling", "逐周期", "#00796e", "o"),
    ("no_feedback", "逐周期关闭反馈", "#c05b20", "^"),
)


def draw(font, out):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": [
                "DejaVu Sans",
                font_manager.FontProperties(fname=font).get_name(),
            ],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9eaebc",
            "axes.labelcolor": "#172f47",
            "xtick.color": "#273c50",
            "ytick.color": "#273c50",
            "text.color": "#172f47",
            "svg.hashsalt": "ch4-feedback",
        }
    )
    rows = report.load(report.FEEDBACK)
    index = {(r["policy"], int(r["seed"])): r for r in rows}
    seeds = sorted({s for _, s in index})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.8))
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe4eb", linewidth=0.65)
    left.grid(axis="y", color="#dbe4eb", linewidth=0.65)
    for policy, name, color, marker in METHODS:
        data = [index[policy, s] for s in seeds]
        x = [float(r["service_ms"]) / 1000 for r in data]
        y = [float(r["p99_ms"]) for r in data]
        left.scatter(
            x, y, s=17, alpha=0.5, color=color, marker=marker, lw=0, label=name
        )
        left.scatter(
            median(x),
            median(y),
            s=53,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidth=1,
            zorder=4,
        )
    left.set(xlabel="四卡累计服务时间（s）", ylabel="整轮响应 P99（ms）")
    left.set_title("（a）每种策略 60 轮实测", fontsize=11, pad=10)
    legend = left.legend(
        frameon=False, loc="upper right", labelspacing=0.35, handletextpad=0.1
    )
    for h in legend.legend_handles:
        h.set_alpha(1)
    right.axvline(0, color="#536676", lw=1, linestyle="--")
    right.set_title("（b）逐周期相对仅段首的配对差", fontsize=11, pad=10)
    right.set(
        xlabel="响应 P99 之差（ms）",
        yticks=[2, 1, 0],
        yticklabels=["全部帧", "段首帧", "更新帧"],
        ylim=(-0.53, 2.6),
    )
    for y, key in enumerate(("update_p99_ms", "start_p99_ms", "p99_ms")):
        diff = [
            float(index["rolling", s][key]) - float(index["immediate", s][key])
            for s in seeds
        ]
        estimates = [
            median(diff[i] for i in sample) for sample in report.draws(len(diff))
        ]
        lo, hi = (percentile(estimates, q) for q in (0.025, 0.975))
        value = median(diff)
        print(key, value, lo, hi, "positive", sum(x > 0 for x in diff))
        right.scatter(
            diff,
            [y + 0.026 * ((i * 7) % 13 - 6) for i in range(len(diff))],
            s=10,
            color="#487185",
            alpha=0.32,
            lw=0,
        )
        right.plot([lo, hi], [y, y], lw=1.6, marker="|", ms=8, color="#00695c")
        right.scatter(
            value,
            y,
            s=15,
            marker="D",
            color="#00695c",
            edgecolor="white",
            lw=0.8,
            zorder=4,
        )
        right.text(
            value,
            y + 0.23,
            f"{value:+.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
    right.margins(x=0.12)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.855, bottom=0.175, wspace=0.31)
    out.mkdir(exist_ok=True, parents=True)
    for ext, meta in [("png", {"Software": "Chapter 4"}), ("svg", {"Date": None})]:
        fig.savefig(out / f"三策略长测与分帧尾时.{ext}", dpi=260, metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=d.CH4 / "paper/figures")
    args = cli.parse_args()
    draw(args.font, args.out)
