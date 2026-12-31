"""Static figures for the completed experiments. Use a font with Chinese glyphs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parents[2]
DATA = R("results/tables/validation")
INK = "#122e41"
TEAL = "#006b69"
BLUE = "#4476a1"
RED = "#b94924"
MUTED = "#4d6879"
GRID = "#d8e2e8"
L = [1, 5, 10, 15, 30, 90]


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def save(fig, out, stem):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        out / (stem + ".png"),
        dpi=285,
        facecolor="white",
        metadata={"Software": "chapter3"},
    )
    plt.close(fig)


def label(ax, x, y, t, size=10, color=INK, align="center", bold=False):
    ax.text(
        x,
        y,
        t,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
    )


def losses(out):
    x = (
        read("E5_primary")
        .query("metric=='total'")
        .set_index(["model", "camera", "zoom", "L"])
    )
    a = read("E5_forecast").set_index(["zoom", "L"])
    fig = plt.figure(figsize=(10.85, 4.14))
    ax = fig.add_axes((0.003, 0.015, 0.994, 0.97))
    ax.set(xlim=(-2.3, 12.42), ylim=(7.36, -1.89))
    ax.set_axis_off()
    fills = ["#d9efed", "#f0f3f5", "#fde7c6", "#f5b577", "#e57b49", "#a43e2d"]

    def tile(x, y, t, col):
        ax.add_patch(
            Rectangle((x + 0.017, y + 0.028), 0.966, 0.944, facecolor=fills[col], lw=0)
        )
        color = (
            TEAL
            if col == 0
            else "white"
            if col == 5
            else "#3d2824"
            if col >= 2
            else INK
        )
        label(ax, x + 0.5, y + 0.5, t, 11, color, bold=col == 5)

    label(ax, -2.14, -1.35, "放大倍率", 10, MUTED, "left")
    label(ax, -2.14, -0.47, "驻留帧数", 10, MUTED, "left")
    label(ax, -2.14, 6.68, "预选卡数 / 方法", 9.6, MUTED, "left")
    for r, model in enumerate(["REGIS", "G1", "G2"]):
        label(
            ax,
            -2.14,
            r * 2 + 1,
            {"REGIS": "REGIS II", "G1": "G1", "G2": "G2"}[model],
            11,
            INK,
            "left",
            bold=True,
        )
        for k, cam in enumerate(["P", "Q"]):
            y = r * 2 + k
            label(ax, -0.36, y + 0.5, cam, 11, MUTED)
            for i, z in enumerate([1, 4]):
                start = i * 6.32
                if y == 0:
                    ax.add_patch(
                        Rectangle((start, -1.76), 6, 0.81, facecolor=INK, lw=0)
                    )
                    label(ax, start + 3, -1.35, f"{z}×", 12, "white", bold=True)
                for j, dwell in enumerate(L):
                    loc = start + j
                    if y == 0:
                        label(ax, loc + 0.5, -0.47, str(dwell), 11, INK, bold=True)
                        n, method = a.loc[(z, dwell), "all"].split("/")
                        label(ax, loc + 0.5, 6.74, n + "/" + method, 8.35, INK)
                    val = x.loc[(model, cam, z, dwell), "loss_pct"]
                    col = int(np.searchsorted([0, 1, 5, 10, 20], val, side="left"))
                    tile(loc, y, "0" if val == 0 else f"{val:.2f}", col)
    for y in [2, 4, 6]:
        ax.plot([-2.14, 12.32], [y, y], color=GRID, linewidth=1, zorder=0)
    save(fig, out, "regional_loss")


def dwell(out):
    h = read("E5_bound")
    fig, axes = plt.subplots(1, 2, figsize=(10.55, 3.8))
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.18, bottom=0.18, top=0.79)
    for idx, ax in enumerate(axes):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_xticks(np.arange(len(L)), [str(t) for t in L])
        ax.set_xlim(-0.58, len(L) - 0.42)
        ax.set_xlabel("视图驻留长度（帧）", labelpad=6, fontsize=10, color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.85)
        if idx == 0:
            ax.set_yticks([-4, 0, 4, 8, 12, 16])
            ax.set_ylim(-5.4, 16.3)
            title = "A    启用 H 后的整段节时（%）"
        else:
            ax.set_yticks([0, 9, 18, 27, 36])
            ax.set_ylim(0, 40.5)
            title = "B    启用 H 后更快的组数（每档 36 组）"
        ax.set_title(title, fontsize=12, weight="normal", loc="left", pad=6, color=INK)
        for i, k in enumerate(["list", "sorted"]):
            gp = h.groupby("L")
            values = (
                gp[k + "_pct"].median()
                if idx == 0
                else gp[k + "_ms"].agg(lambda s: (s > 0).sum())
            )
            color = [BLUE, TEAL][i]
            xpos = np.arange(6) + (i - 0.5) * 0.406
            ax.bar(
                xpos,
                values.loc[L],
                color=color,
                width=0.36,
                label=["无序表", "有序表"][i],
                zorder=2,
            )
            for x, v in zip(xpos, values.loc[L], strict=True):
                if idx == 0:
                    label(
                        ax,
                        x,
                        v + (0.87 if v >= 0 else -0.87),
                        f"{v:.1f}".replace("-", "−"),
                        9.2,
                        INK,
                    )
                else:
                    label(ax, x, v + 1.65, str(int(v)), 9.5, INK)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        fontsize=10.4,
        labelcolor=INK,
    )
    save(fig, out, "bound_dwell")


def limits(out):
    a = read("E5_budget")
    a = a[
        ((a.budget == "peak") & (a.limit_GB == 0))
        | ((a.budget == "none") & (a.limit_GB.isin([2, 2.5])))
    ]
    a = a.sort_values(["budget", "limit_ms", "limit_GB"], ascending=[False, True, True])
    fig = plt.figure(figsize=(10.3, 3.06))
    ax = fig.add_axes([0.16, 0.045, 0.822, 0.80])
    ax.set_xlim(0, 72)
    ax.set_ylim(4.5, -0.5)
    ax.set_yticks(
        np.arange(5),
        ["全程 1 ms", "全程 2 ms", "全程 5 ms", "每卡 2 GB", "每卡 2.5 GB"],
    )
    ax.set_xticks([])
    ax.tick_params(length=0, labelsize=11, pad=10, labelcolor=INK)
    ax.spines[:].set_visible(False)
    left = np.zeros(5)
    for key, text, c, ink in [
        ("valid", "合格", TEAL, "white"),
        ("overrun", "超限", RED, "white"),
        ("false_reject", "有解却拒选", "#f6c572", INK),
        ("no_feasible", "实测无解", "#d9e2e9", INK),
    ]:
        n = a[key].to_numpy()
        ax.barh(np.arange(5), n, height=0.76, left=left, color=c, label=text)
        for i, num in enumerate(n):
            if num:
                label(ax, left[i] + num / 2, i, str(int(num)), 11.3, ink, bold=True)
        left += n
    if not np.all(left == 72):
        raise ValueError("coverage")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.53, 1.015),
        fontsize=10.8,
        labelcolor=INK,
    )
    save(fig, out, "budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=R("paper/figures"))
    args = parser.parse_args()
    font_manager.fontManager.addfont(args.font)
    cjk = font_manager.FontProperties(fname=args.font).get_name()
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", cjk],
            "axes.unicode_minus": True,
            "text.color": INK,
        }
    )
    losses(args.out)
    dwell(args.out)
    limits(args.out)


if __name__ == "__main__":
    main()
