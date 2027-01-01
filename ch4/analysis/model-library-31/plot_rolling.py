"""Reproduce the scheduling figures from the paired short runs."""

import argparse
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CH4 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CH4 / "src" / "model-library-31"))
sys.path.insert(0, str(CH4 / "analysis" / "model-library-31"))

from experiment import BUDGET, HERE, LENGTH, read
from matplotlib import font_manager
from rolling import MODES
from rolling_report import ablation_summary, paired_effects

RESULTS = HERE.parents[1] / "results" / "model-library-31"

STYLES = {
    "key": ("固定单键", "#45596e", "--", "s"),
    "table": ("固定有序表", "#b74725", ":", "^"),
    "immediate": ("仅段首决策", "#4468aa", "-.", "D"),
    "rolling": ("逐周期决策", "#007669", "-", "o"),
}


def save(fig, folder, name):
    for ext, metadata in [("png", {"Software": "Chapter 4"}), ("svg", {"Date": None})]:
        fig.savefig(folder / f"{name}.{ext}", dpi=260, metadata=metadata)
    plt.close(fig)


def paired_plot(folder):
    results = list(paired_effects(read(RESULTS / "paired/summary.csv")))
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.25))
    for ax, metric, prefix, color, marker in [
        (left, "saving_pct", "saving", "#007669", "o"),
        (right, "p99_delta_ms", "p99", "#b74725", "D"),
    ]:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dae3ec", lw=0.7)
        ax.axvline(0, color="#6a737d", ls="--", lw=1)
        ax.set_yticks(range(len(results)), [f"{v}%" for v in MODES.values()])
        ax.set_ylim(len(results) - 0.4, -0.6)
        ax.margins(x=0.07)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        for i, row in enumerate(results):
            low, high = row[prefix + "_lo"], row[prefix + "_hi"]
            ax.hlines(i, low, high, color=color, lw=2)
            ax.vlines([low, high], i - 0.092, i + 0.092, color=color, lw=1.4)
            value = row[metric]
            ax.plot(value, i, marker=marker, ms=6, color=color)
            label = f"{value:.2f}%" if ax is left else f"{value:+.3f}"
            ax.text(
                1.03,
                i,
                label,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                color=color,
                size=9,
            )
    left.set_ylabel("强制同步比例", labelpad=6)
    left.set_title("（a）四卡累计服务时间节省率", size=11, pad=10)
    left.set_xlabel("较仅段首决策节省（%）", labelpad=6)
    right.set_title("（b）帧响应时间 P99 的变化", size=11, pad=10)
    right.set_xlabel("逐周期减仅段首（ms）", labelpad=6)
    fig.subplots_adjust(left=0.115, right=0.91, top=0.86, bottom=0.2, wspace=0.52)
    save(fig, folder, "建表时机配对复测")


def ablation_plot(folder):
    rows = read(RESULTS / "ablation/summary.csv")
    effects = list(paired_effects(rows, "ablation"))
    passed = {(r["mode"], r["policy"]): r["passed"] for r in ablation_summary(rows)}
    labels = {
        "no_feedback": "关闭反馈",
        "no_margin": "取消余量",
        "no_feedback_no_margin": "关闭反馈并取消余量",
        "mean": "按模型和方法取均值",
        "count": "按请求计数",
    }
    fig, (left, right, score) = plt.subplots(
        1, 3, figsize=(8.5, 3.65), gridspec_kw={"width_ratios": [1.05, 1, 0.43]}
    )
    for ax in (left, right, score):
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_yticks(range(len(labels)), list(labels.values()) if ax is left else [])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines["left"].set_visible(False)
        for i in (0, 2, 4):
            ax.axhspan(i - 0.5, i + 0.5, facecolor="#f2f6f9", zorder=-1)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d5dfe8", lw=0.65)
        ax.set_xlim(left=0, right=30 if ax is left else 20)
        ax.set_xticks(range(0, 31 if ax is left else 21, 5))
    for mode, color, marker, offset in [
        ("sync75", "#007669", "o", -0.17),
        ("together", "#a84822", "D", 0.17),
    ]:
        subset = {r["policy"]: r for r in effects if r["mode"] == mode}
        for i, policy in enumerate(labels):
            row = subset[policy]
            y = i + offset
            for ax, metric, prefix in [
                (left, "saving_pct", "saving"),
                (right, "p99_delta_ms", "p99"),
            ]:
                lo, hi = row[prefix + "_lo"], row[prefix + "_hi"]
                ax.hlines(y, lo, hi, color=color, lw=1.6)
                ax.vlines([lo, hi], y - 0.07, y + 0.07, color=color, lw=1)
                ax.plot(
                    row[metric],
                    y,
                    marker=marker,
                    ms=4.5,
                    color=color,
                    label=f"{MODES[mode]}% 同步" if not i else None,
                )
            score.text(
                0.5,
                y,
                f"{passed[mode, policy]}/20",
                color=color,
                ha="center",
                va="center",
                size=9,
            )
    score.spines["bottom"].set_visible(False)
    score.set_xticks([])
    score.set_title("全员达标轮数", size=10, pad=8)
    left.set_title("累计服务时间节省率", size=10, pad=8)
    right.set_title("响应时间 P99 配对差", size=10, pad=8)
    left.set_xlabel("较原策略节省（%）", labelpad=5)
    right.set_xlabel("变体减原策略（ms）", labelpad=5)
    fig.legend(
        *left.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
    )
    fig.subplots_adjust(left=0.2, right=0.978, bottom=0.17, top=0.796, wspace=0.2)
    save(fig, folder, "逐周期调度消融")


def timeline(folder):
    data = read(RESULTS / "balanced/sync_ticks.csv.gz")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.8))
    for ax, metric in [(left, "tables"), (right, "last_ms")]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae3ec", lw=0.7)
        ax.set_xticks(range(1, LENGTH + 1, 2))
        ax.set_xlabel("视图段内帧序号", labelpad=5)
        for policy, (label, color, style, marker) in STYLES.items():
            groups = [[] for _ in range(LENGTH)]
            for row in data:
                if row["policy"] == policy:
                    groups[int(row["tick"]) % LENGTH].append(float(row[metric]))
            ax.plot(
                range(1, LENGTH + 1),
                list(map(statistics.median, groups)),
                color=color,
                label=label,
                marker=marker,
                ls=style,
                lw=2 if policy == "rolling" else 1.5,
                ms=4.5,
                mfc=color if policy == "rolling" else "white",
            )
    left.set_ylim(-4, 66)
    left.set_yticks([0, 15, 30, 45, 62])
    left.set_ylabel("使用有序表的会话数")
    left.set_title("（a）换视图后的建表进度", size=11, pad=10)
    right.set_ylim(0, 36)
    right.set_ylabel("最晚完成帧的响应时间（ms）")
    right.axhline(BUDGET, color="#6a737d", ls=(0, (4, 4)), lw=1)
    right.text(5.1, BUDGET + 1.2, "60 Hz 时限 16.67 ms", color="#535e6e", size=9)
    right.set_title("（b）各周期的最后一帧", size=11, pad=10)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.7,
    )
    fig.subplots_adjust(left=0.085, right=0.983, top=0.771, bottom=0.17, wspace=0.31)
    save(fig, folder, "全同步建表时序")


def draw(font, folder):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": [
                "DejaVu Sans",
                font_manager.FontProperties(fname=font).get_name(),
            ],
            "font.size": 10,
            "text.color": "#183553",
            "axes.labelcolor": "#183553",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#99aabe",
            "xtick.color": "#34495e",
            "ytick.color": "#34495e",
            "svg.hashsalt": "ch4-rolling",
        }
    )
    data = read(RESULTS / "balanced/summary.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.8))
    for ax, metric, scale in [(left, "service_ms", 1000), (right, "p99_ms", 1)]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae3ec", lw=0.7)
        ax.set_xticks(list(MODES.values()))
        ax.set_xlabel("强制同步的会话比例（%）", labelpad=5)
        for policy, (label, color, style, marker) in STYLES.items():
            groups = [
                [
                    float(r[metric]) / scale
                    for r in data
                    if r["mode"] == mode and r["policy"] == policy
                ]
                for mode in MODES
            ]
            x = list(MODES.values())
            ax.vlines(
                x,
                list(map(min, groups)),
                list(map(max, groups)),
                colors=color,
                alpha=0.45,
                lw=1.5,
            )
            ax.plot(
                x,
                list(map(statistics.median, groups)),
                color=color,
                label=label,
                marker=marker,
                ls=style,
                lw=2 if policy == "rolling" else 1.6,
                ms=5,
                mfc=color if policy == "rolling" else "white",
            )
    left.set_ylabel("四卡累计服务时间（s）")
    left.set_ylim(2.35, 4.42)
    left.set_title("（a）每轮 11,160 帧的工作量", size=11, pad=10)
    right.set_ylabel("帧响应时间 P99（ms）")
    right.set_ylim(5, 31)
    right.axhline(BUDGET, color="#6a737d", ls=(0, (4, 4)), lw=1)
    right.text(0, BUDGET + 0.9, "60 Hz 时限 16.67 ms", color="#535e6e", size=9)
    right.set_title("（b）帧响应时间的尾部", size=11, pad=10)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.7,
    )
    fig.subplots_adjust(left=0.085, right=0.983, top=0.771, bottom=0.17, wspace=0.31)
    save(fig, folder, "同步比例与滚动建表")
    timeline(folder)
    paired_plot(folder)
    ablation_plot(folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=HERE.parents[1] / "paper" / "figures")
    args = cli.parse_args()
    draw(args.font, args.out)
