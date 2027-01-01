"""Plot measured and predicted 15-frame service savings for every target model."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from transfer import costs, d, per_view


def gain(values):
    key, table = per_view(values)
    return key - table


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
            "svg.hashsalt": "ch4-transfer",
        }
    )
    observed = costs()
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.75))
    panels = [
        ("cross", "（a）29 个多层窗口", (-0.26, 4.2), (-0.26, 4.2)),
        ("catalog", "（b）99 个单层窗口", (-0.09, 1.01), (-0.15, 0.53)),
    ]
    for ax, (study, title, xlim, ylim) in zip(axes, panels, strict=True):
        ids = [i for i in d.targets(study) if study == "cross" or d.is_single(i)]
        prices = d.parameters(study)
        x = [gain(observed[i]) for i in ids]
        ax.set(xlim=xlim, ylim=ylim, xlabel="Q1 实测节省时间（ms）")
        ax.set_title(title, fontsize=11, pad=9)
        ax.set_axisbelow(True)
        ax.grid(color="#e0e7ef", lw=0.65)
        ax.axhline(0, color="#8294a8", lw=0.9)
        ax.axvline(0, color="#8294a8", lw=0.9)
        ax.plot(xlim, xlim, "--", color="#6a737d", lw=1, label="估计与实测相等")
        ax.add_patch(
            Rectangle(
                (0, ylim[0]),
                xlim[1],
                -ylim[0],
                fc="#fbe8dd",
                ec="none",
                zorder=0,
                label="低估至放弃建表",
            )
        )
        for profile, color, marker, name in [
            ("short", "#007669", "o", "目标 30 帧"),
            ("full", "#4468aa", "^", "目标 180 帧"),
        ]:
            y = [gain(prices[profile, i]) for i in ids]
            ax.scatter(
                x,
                y,
                marker=marker,
                edgecolor=color,
                s=22,
                linewidth=0.85,
                facecolor="none" if profile == "full" else color,
                alpha=0.85,
                label=name,
            )
    axes[0].set_ylabel("P1 估计节省时间（ms）")
    axes[0].set_xticks(range(5))
    axes[0].set_yticks(range(5))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        [handles[i] for i in (2, 3, 0, 1)],
        [names[i] for i in (2, 3, 0, 1)],
        loc="upper center",
        ncol=4,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.073, right=0.975, top=0.77, bottom=0.16, wspace=0.26)
    folder.mkdir(exist_ok=True, parents=True)
    for ext, meta in [("png", {"Software": "Chapter 4"}), ("svg", {"Date": None})]:
        fig.savefig(folder / f"校准与建表收益.{ext}", dpi=260, metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=d.CH4 / "paper" / "figures")
    args = cli.parse_args()
    draw(args.font, args.out)
