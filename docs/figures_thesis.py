"""Generate the three vector diagrams and the within-seed effect plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from recompute import CH4, interval, paired

DOCS = Path(__file__).resolve().parent
FIGURES = DOCS / "figures"
BUILD = DOCS.parent / "build" / "docs"
for path in Path("/usr/share/fonts/opentype/noto").glob("NotoSansCJKsc*.otf"):
    matplotlib.font_manager.fontManager.addfont(path)
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "svg.hashsalt": "thesis",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }
)
INK = "#162e44"
GREEN = "#13665e"


def diagram(name, headings, rows):
    height = 0.46 + 0.53 * len(rows)
    fig = plt.figure(figsize=(7.85, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 7.85), ylim=(0, height))
    ax.set_axis_off()
    positions = [0.08, 2.45, 5.34]
    widths = [1.94, 2.46, 2.43]
    for x, width, title in zip(positions, widths, headings):
        ax.text(
            x + width / 2,
            height - 0.20,
            title,
            size=12,
            ha="center",
            va="center",
            color=INK,
        )
        ax.plot([x, x + width], [height - 0.39] * 2, lw=1.1, color=INK)
    for i, row in enumerate(rows):
        y = height - 0.665 - 0.53 * i
        for j, (label, x, width) in enumerate(zip(row, positions, widths)):
            ax.add_patch(
                Rectangle(
                    (x, y - 0.21),
                    width,
                    0.42,
                    fc=["#e8eef4", "#f1f3f5", "#e2f1ec"][j],
                    ec="none",
                )
            )
            ax.text(
                x + width / 2,
                y,
                label,
                size=10.6,
                ha="center",
                va="center",
                color=GREEN if j == 2 else INK,
            )
            if j < 2:
                ax.annotate(
                    "",
                    (positions[j + 1] - 0.02, y),
                    (x + width + 0.02, y),
                    arrowprops={"arrowstyle": "->", "color": "#435967", "lw": 1},
                )
    fig.savefig(FIGURES / (name + ".svg"), metadata={"Date": None})
    fig.savefig(BUILD / (name + ".png"), dpi=360)
    fig.savefig(BUILD / (name + ".pdf"))
    plt.close(fig)


def effect_plot():
    short = pd.read_csv(CH4 / "model-library-31/paired/summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.85, 3.0))
    fig.subplots_adjust(left=0.11, bottom=0.22, right=0.97, top=0.84, wspace=0.28)
    for i, mode in enumerate(["mixed", "sync25", "sync50", "sync75", "together"]):
        values = paired(short[short["mode"] == mode])
        median, (low, high) = interval(values)
        for j, ax in enumerate(axes):
            ax.errorbar(
                median[j],
                i,
                xerr=[[median[j] - low[j]], [high[j] - median[j]]],
                color=[GREEN, INK][j],
                fmt="o",
                capsize=3,
                lw=1.4,
                ms=5,
            )
    for j, ax in enumerate(axes):
        ax.axvline(0, color="#637883", lw=0.9, ls="--")
        ax.set_yticks(range(5), [f"{i * 25}%" for i in range(5)])
        ax.set_ylim(4.5, -0.5)
        ax.set_title(["累计服务时间节时率（%）", "响应 P99 配对差（ms）"][j], size=11)
        ax.grid(axis="x", lw=0.5, color="#dce3e7")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9.5)
    axes[0].set_ylabel("强制同步比例")
    axes[0].set_xticks([0, 5, 10, 15])
    axes[1].set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    fig.text(
        0.53,
        0.04,
        "每档 20 对回放，点为配对中位数，横线为 95% 区间",
        ha="center",
        size=9.5,
    )
    fig.savefig(DOCS.parent / "ch4/paper/figures/ch4_paired.png", dpi=360)
    plt.close(fig)


def ablation_plot():
    data = pd.read_csv(CH4 / "model-library-31/ablation/summary.csv")
    labels = {
        "no_feedback": "关闭反馈",
        "no_margin": "取消余量",
        "no_feedback_no_margin": "关闭反馈并取消余量",
        "mean": "按模型和方法取均值",
        "count": "按请求计数",
    }
    fig, axes = plt.subplots(
        1, 3, figsize=(8.5, 3.65), gridspec_kw={"width_ratios": [1.05, 1, 0.46]}
    )
    fig.subplots_adjust(left=0.195, right=0.98, bottom=0.17, top=0.79, wspace=0.22)
    for j, (ax, title) in enumerate(
        zip(axes, ["累计服务时间节时率", "响应 P99 配对差", "全员达标轮数"])
    ):
        ax.set_title(title, size=10, pad=9)
        ax.set_yticks(range(5), list(labels) if j == 0 else [""] * 5)
        if j == 0:
            ax.set_yticklabels(list(labels.values()))
        ax.set_ylim(4.5, -0.5)
        ax.tick_params(length=0, pad=5, labelsize=9.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for y in (0, 2, 4):
            ax.axhspan(y - 0.5, y + 0.5, fc="#eef3f6")
        if j < 2:
            ax.set_xlim(0, 30 if j == 0 else 20)
            ax.set_xticks(range(0, 31 if j == 0 else 21, 5))
            ax.grid(axis="x", lw=0.5, color="#dce3e7")
            ax.set_xlabel(["较原策略节省（%）", "变体减原策略（ms）"][j], size=9.5)
        else:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
    for mode, title, color, fmt, off in [
        ("sync75", "75% 同步", GREEN, "o", -0.17),
        ("together", "100% 同步", "#a84822", "D", 0.17),
    ]:
        group = data[data["mode"] == mode]
        for i, policy in enumerate(labels):
            values = paired(group, "rolling", policy)
            estimate, (lo, hi) = interval(values)
            for k, ax in enumerate(axes[:2]):
                ax.errorbar(
                    estimate[k],
                    i + off,
                    xerr=[[estimate[k] - lo[k]], [hi[k] - estimate[k]]],
                    color=color,
                    fmt=fmt,
                    capsize=2,
                    lw=1.5,
                    ms=4.5,
                    label=title if i == 0 else None,
                )
            passes = (group[group.policy == policy].users_over_1pct == 0).sum()
            axes[2].text(
                0.5,
                i + off,
                f"{passes}/{len(values)}",
                color=color,
                size=9.5,
                ha="center",
                va="center",
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
    )
    fig.savefig(DOCS.parent / "ch4/paper/figures/ch4_ablation.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    BUILD.mkdir(parents=True, exist_ok=True)
    diagram(
        "ch1_research_map",
        ["研究问题", "方法与代价", "验证对象"],
        [
            ["分区内片元失效", "恢复旧键并检查新增片元", "局部键与合成副本"],
            ["固定视图反复编辑", "按起始与更新代价选配置", "整段时间与尾部帧时"],
            ["四副本热点放置", "按可胜区间分配私有表", "双覆盖预算与逐卡占用"],
            ["双副本多模型调度", "按剩余帧时重估建表收益", "服务时间与逐人迟到率"],
        ],
    )
    diagram(
        "ch2_related_work",
        ["研究方向", "可复用的状态", "本文考察的变化"],
        [
            ["地质模型剖切", "视线与层面交点", "裁剪阈值与地层显隐"],
            ["增量可见性", "可见域与图块记录", "旧胜者失格与新增竞争"],
            ["多片元缓冲", "像素候选与键序", "可见片元与背景查询"],
            ["并行绘制", "各分区的局部结果", "远端副本的跨帧有效性"],
            ["多用户服务", "几何副本与私有视图表", "并发建表与排队时间"],
        ],
    )
    diagram(
        "ch5_future_work",
        ["已有观察", "后续研究", "验证指标"],
        [
            ["启动迟到与交接滞后", "开放到达下的准入与迁移", "首帧迟到率与接纳人数"],
            ["短段建表难以回本", "在线估计剩余视图长度", "未回本段数与服务时间"],
            ["同构设备与静态界面", "扩展设备与几何类型", "一致性与峰值显存"],
            ["受控编辑序列", "真实地质会商任务评价", "任务用时与解释正确率"],
        ],
    )
    effect_plot()
    ablation_plot()
