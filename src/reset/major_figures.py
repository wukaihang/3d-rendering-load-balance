"""Replot Chapter 3 directly from checked records. Requires a CJK typeface."""

import argparse
import gzip
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, FancyBboxPatch
import pandas as pd
import numpy as np

DOC = Path("docs/第三章小论文")
R = Path("results/revision")
D = Path("results/major/derived")
INK = "#183553"
TEAL = "#00766b"
DARK = "#34495e"
RED = "#b84726"
VIOLET = "#7550a4"
LIGHT = "#e4edf1"
BLUE = "#3065aa"


def setup(font, output):
    global DEST
    DEST = output
    output.mkdir(exist_ok=True, parents=True)
    name = "Noto Sans CJK SC"
    if font:
        font_manager.fontManager.addfont(font)
        name = font_manager.FontProperties(fname=font).get_name()
    font_manager.findfont(name, fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", name],
            "text.color": INK,
            "font.size": 11.5,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": "#9eaebe",
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 9.0,
            "axes.titlesize": 12.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "axes.unicode_minus": True,
            "figure.dpi": 125,
            "savefig.dpi": 250,
            "figure.facecolor": "white",
        }
    )


def finish(fig, key):
    fig.savefig(
        DEST / (key + ".png"),
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"Software": "Chapter 3 data figures"},
    )
    plt.close(fig)


def maps():
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 2.6), layout="constrained")
    for ax, i, h in zip(axes, [0, 10, 20], ["全部显示", "隐藏 A、B", "隐藏 B、C、D"]):
        raw = gzip.decompress((R / ("z2e42" + str(i) + ".rgba.gz")).read_bytes())
        ax.imshow(np.frombuffer(raw, np.uint8).reshape((1080, 1920, 4)), interpolation="nearest")
        ax.set_title(f"第 {i} 帧    {h}")
        ax.axis("off")
    finish(fig, "regis")
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 2.6), layout="constrained")
    for ax, fn, label, count in zip(
        axes,
        ["final.mask", "tiles.mask", "final.pixels"],
        ["历史失效", "输入变化", "局部键变化"],
        [52, 463, 167718],
    ):
        mask = np.fromfile(R / "tiles" / fn, dtype="uint8")
        if fn.endswith("mask"):
            assert (1 - mask).sum() == count
            data = np.repeat(np.repeat(1 - mask.reshape(34, 60), 32, 0), 32, 1)[:1080]
            unit = "块"
        else:
            assert mask.sum() == count
            data = mask.reshape(1080, 1920)
            assert np.pad(data, [(0, 8), (0, 0)]).reshape(34, 32, 60, 32).max(axis=(1, 3)).sum() == 227
            unit = "像素"
        ax.imshow(data, cmap=ListedColormap([LIGHT, TEAL]), vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{label}    {count:,} {unit}")
        ax.axis("off")
    finish(fig, "maps")


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, t, col=INK, width=2.2, height=0.55):
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.005,rounding_size=0.055",
            lw=0.8,
            edgecolor=col + "50",
            facecolor=col + "0f",
        )
    )
    ax.text(x, y, t, ha="center", va="center", color=col, fontsize=12.4)


def diagrams():
    fig, ax = canvas(9.3, 3.4)
    for r, (h, fields) in enumerate(
        [
            ("交互时刻", ["t = 0", "t = 1", "t = 2"]),
            ("GPU A 的局部深度", ["4", "6", "6"]),
            ("GPU B 的局部深度", ["2", "2", "隐藏"]),
            ("正确的合成深度", ["2", "2", "6"]),
            ("漏传 A 的合成深度", ["2", "2", "4"]),
        ]
    ):
        y = 3.12 - 0.69 * r
        ax.text(0.05, y, h, va="center", color=TEAL if r == 3 else RED if r == 4 else INK, fontsize=12.3)
        for j, t in enumerate(fields):
            col = TEAL if r == 3 or (r == 1 and j == 1) else RED if r == 4 and j == 2 else INK
            x = 3.45 + 2.42 * j
            if r:
                box(ax, x, y, t, col, 1.96, 0.55)
            else:
                ax.text(x, y, t, ha="center", va="center", color=DARK, fontsize=12.5, style="italic")
    finish(fig, "occlusion")
    fig, ax = canvas(10, 3.25)
    for i in range(6):
        for j in range(3):
            ax.add_patch(
                Rectangle(
                    (i + 0.06, j + 0.12),
                    1,
                    1,
                    ec="#a3b8c2",
                    lw=0.8,
                    fc="#f9e3dd" if (i, j) == (1, 1) else "white",
                )
            )
    ax.scatter([1.54], [1.68], marker="x", s=90, c=RED, lw=2.5)
    ax.scatter([4.75], [2.52], marker="^", s=84, c=TEAL)
    for x, y, w, h, c in [
        (0.55, 1.10, 2.3, 0.80, RED),
        (3.8, 1.89, 1.63, 0.88, TEAL),
        (3.2, 0.30, 1.85, 0.62, INK),
    ]:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=1.95, ls="--"))
    for y, t, color in [
        (2.55, "新增候选参与竞争", TEAL),
        (1.54, "历史失效，恢复图块", RED),
        (0.53, "无需更新的簇", INK),
    ]:
        ax.plot([6.43, 6.91], [y, y], c=color, lw=1.95, ls="--")
        ax.text(7.10, y, t, color=color, va="center", fontsize=12.6)
    finish(fig, "dirty")
    fig, ax = canvas(11.25, 2.04)

    def arrow(x, y, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x, y), arrowprops=dict(arrowstyle="->", color="#547080", lw=1.4))

    for k, (y, labels) in enumerate(
        [
            (1.66, ["分区局部键", "比较 64 位键", "压紧变化游程", "编号或清除标记"]),
            (0.38, ["全局最小键", "合成活动组", "更新缓存与目录", "重建键或清除"]),
        ]
    ):
        for i, label in enumerate(labels):
            x = 1.24 + 2.92 * i
            box(ax, x, y, label, TEAL if k else INK, 2.33, 0.68)
            if i:
                start, end = x - 1.72, x - 1.20
                if k:
                    start, end = end, start
                arrow(start, y, end, y)
    arrow(10, 1.30, 10, 0.74)
    finish(fig, "protocol")


def paired():
    raw = pd.read_csv(R / "rounds.csv")
    fig, ax = plt.subplots(figsize=(8, 2.85), layout="constrained")
    names = []
    for y, (batch, trace, lab) in enumerate(
        [
            ("fresh", "slow", "REGIS 低频"),
            ("fresh", "medium", "REGIS 中频"),
            ("fresh", "rapid", "REGIS 高频"),
            ("cross", "slow", "DGM 低频"),
            ("cross", "rapid", "DGM 高频"),
        ]
    ):
        names.append(lab)
        data = raw[(raw.batch == batch) & (raw.trace == trace)].pivot(
            index="round", columns="method", values="total"
        )
        diff = data.incV - data.final
        assert len(diff) == 5
        ax.scatter(
            diff,
            y + np.linspace(-0.19, 0.19, len(diff)),
            c=[RED if t < 0 else TEAL for t in diff],
            s=28,
            zorder=3,
        )
        ax.plot([diff.median(), diff.median()], [y - 0.28, y + 0.28], color=INK, lw=1.9, zorder=2)
    ax.set_yticks(range(5), names)
    ax.axvline(0, color=RED, lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("仅重绘减联合的整段耗时差（ms）")
    ax.tick_params(axis="y", length=0, pad=9)
    ax.spines.left.set_visible(False)
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    finish(fig, "paired_review")


def coverage():
    a = pd.read_csv(R / "pairs.csv")
    g = pd.read_csv(R / "per_gpu.csv")
    s = (
        g.query("gpu>0 and batch in ['row','layer']").groupby(["batch", "trace"])[["live", "change"]].mean()
        * 100
    )
    s["gain"] = a.query("metric=='total' and baseline=='incV'").set_index(["batch", "trace"]).saved_pct
    assert len(s) == 18 and s.notna().all().all()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), layout="constrained", sharey=True)
    for ax, k, label, ticks in zip(
        axes,
        ["live", "change"],
        ["远端非空率（%）", "局部键变化率（%）"],
        [[0.1, 0.3, 1, 3, 10, 30], [0.02, 0.05, 0.1, 0.3, 1, 3]],
    ):
        for part, col, t, mark in [("row", INK, "行序", "o"), ("layer", TEAL, "分层", "^")]:
            q = s.loc[part]
            ax.scatter(q[k], q.gain, c=col, label=t, marker=mark, s=45)
        ax.set(xscale="log", xlabel=label)
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y", color=LIGHT)
        ax.axhline(0, color=RED, lw=0.85)
        ax.legend(loc="upper left", fontsize=10.4)
    axes[0].set_ylabel("联合相对仅重绘的节时（%）")
    finish(fig, "coverage")


def dwell():
    a = pd.read_csv(D / "height/summary.csv").pivot(index="trace", columns="method", values="total")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    fig.subplots_adjust(bottom=0.18, top=0.76, left=0.09, right=0.98, wspace=0.22)
    dwell = [1, 5, 15, 60, 180]
    for z, ax in zip((1, 4), axes):
        v = a.loc[[f"z{z}d{d}" for d in dwell]]
        for k, title, col, fmt, ls in [
            ("final", "单键联合", INK, "o", "-"),
            ("sorted", "有序表", RED, "s", "--"),
            ("top4HC", "前四 HC", VIOLET, "^", ":"),
            ("sortedH", "有序表 H", TEAL, "D", "-"),
        ]:
            ax.plot(
                dwell,
                v[k],
                marker=fmt,
                ls=ls,
                markerfacecolor="white",
                markeredgewidth=1.55,
                ms=6,
                color=col,
                label=title,
                lw=1.95,
            )
        ax.set(xscale="log", yscale="log", xlabel="驻留长度（帧）")
        ax.set_xticks(dwell, dwell)
        ax.set_title(f"投影放大 {z} 倍", loc="left", size=12)
        ys = [50, 75, 100, 150, 200, 300, 450] if z == 1 else [100, 150, 200, 300, 450, 700, 1100]
        ax.set_yticks(ys, ys)
        ax.grid(axis="y", color=LIGHT)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(ticker.NullLocator())
    axes[0].set_ylabel("360 帧整段时间（ms）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.52, 1.02), columnspacing=2.0)
    finish(fig, "dwell")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", type=Path)
    ap.add_argument("--out", type=Path, default=DOC / "figures")
    args = ap.parse_args()
    setup(args.font, args.out)
    maps()
    diagrams()
    paired()
    coverage()
    dwell()
