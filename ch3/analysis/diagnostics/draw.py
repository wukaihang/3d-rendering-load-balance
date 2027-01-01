"""Reproducible bilingual diagrams and camera-ready plots for the revised manuscript.

Figure 1 uses the three archived reference buffers. Pass --skip-frames to
regenerate the other seven from the compact CSVs. No benchmarks are called.
The Chinese font must be a local copy of Noto Sans CJK SC (Regular).
"""
import sys
from pathlib import Path

import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from paper_tables import data

ROOT = Path(__file__).resolve().parent
CH3 = ROOT.parents[1]
INK = "#162e40"
SLATE = "#4a6070"
GRID = "#d1dce3"
PANEL = "#f3f6f8"
TEAL = "#006c68"
TEAL_BG = "#ddf2eb"
OCHRE = "#a44715"
OCHRE_BG = "#fbeada"
RED = "#a33543"
RED_BG = "#f9e3e7"
BLUE = "#235899"
BLUE_BG = "#e3eef9"
WHITE = "#ffffff"
DARK = "#112638"
BW = 720
MEASURE = TextToPath()


class Canvas:
    """A fixed physical width shared between English and Chinese editions."""

    def __init__(self, h, en, font):
        self.h = h
        self.en = en
        self.font = font
        self.fig = plt.figure(figsize=(BW / 72, h / 72), dpi=72, facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, BW), ylim=(h, 0))
        self.ax.axis("off")
        self.labels = []

    def tr(self, cn, en):
        return en if self.en else cn

    def text(
        self, x, y, txt, size=13, color=INK, align="center", bold=False, width=None
    ):
        label = str(txt)
        cn = any(ord(c) >= 0x3000 for c in label)
        font = (
            FontProperties(fname=str(self.font), size=size)
            if cn
            else FontProperties(
                family="DejaVu Sans", size=size, weight="bold" if bold else "regular"
            )
        )
        length = max(
            MEASURE.get_text_width_height_descent(t, font, False)[0]
            for t in label.splitlines()
        )
        if width is not None and length > width:
            size *= width / length
            font.set_size(size)
        if size < 10.35:
            raise ValueError(f"{label} would be too small at {size:.2f} pt")
        a = self.ax.text(
            x,
            y,
            label,
            ha=align,
            va="center",
            color=color,
            fontproperties=font,
            linespacing=1.28,
            zorder=6,
        )
        if cn and bold:
            import matplotlib.patheffects as effects

            a.set_path_effects([effects.withStroke(linewidth=0.46, foreground=color)])
        self.labels.append(a)

    def rect(self, x, y, w, h, fill=WHITE, edge="none", lw=0.9, r=0, dash="-"):
        p = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fill,
            ec=edge,
            lw=lw,
            ls=dash,
            zorder=1,
        )
        self.ax.add_patch(p)

    def path(self, pts, color=SLATE, lw=1.15, style="-", arrow=False):
        a, b = zip(*pts, strict=True)
        self.ax.plot(
            a,
            b,
            color=color,
            lw=lw,
            ls=style,
            zorder=3,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        if arrow:
            dx, dy = np.array(pts[-1]) - np.array(pts[-2])
            dx, dy = dx / np.hypot(dx, dy), dy / np.hypot(dx, dy)
            x, y = pts[-1]
            tri = [
                (x, y),
                (x - 7 * dx + 3.4 * dy, y - 7 * dy - 3.4 * dx),
                (x - 7 * dx - 3.4 * dy, y - 7 * dy + 3.4 * dx),
            ]
            self.ax.add_patch(mpatches.Polygon(tri, fc=color, ec="none", zorder=4))

    def point(self, x, y, c=BLUE, m="o", s=7, fill=None):
        self.ax.plot(
            [x], [y], marker=m, mec=c, mew=1.45, mfc=fill or c, ms=s, ls="", zorder=5
        )

    def title(self, x, y, letter, text, width=295):
        self.text(x, y, letter, 14, TEAL, "left", True)
        self.text(x + 23, y, text, 15, INK, "left", True, width)

    def gridline(self, x1, y1, x2, y2):
        self.ax.plot([x1, x2], [y1, y2], color=GRID, lw=0.82, zorder=0)

    def save(self, name, folder, vector, preview):
        folder.mkdir(parents=True, exist_ok=True)
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        rects = []
        for a in self.labels:
            b = a.get_window_extent(renderer)
            if (
                b.xmin < -0.5
                or b.xmax > BW + 0.5
                or b.ymin < -0.5
                or b.ymax > self.h + 0.5
            ):
                raise ValueError((name, "out of bounds", a.get_text(), b.bounds))
            for prev, old in rects:
                if b.shrunk(0.98, 0.92).overlaps(old.shrunk(0.98, 0.92)):
                    print("inspect", name, prev.get_text(), a.get_text())
            rects.append((a, b))
        base = {"dwell": "cache_dwell", "losses": "selection_losses"}.get(name, name)
        self.fig.savefig(
            folder / (base + ".png"),
            dpi=300,
            metadata={"Software": "chapter3 scientific figures"},
        )
        if vector:
            vector.mkdir(parents=True, exist_ok=True)
            self.fig.savefig(
                vector / (base + ".svg"),
                metadata={"Date": None, "Creator": "chapter3 scientific figures"},
            )
        if preview:
            preview.mkdir(parents=True, exist_ok=True)
            self.fig.savefig(preview / (base + ".png"), dpi=84)
        plt.close(self.fig)


def stale(en, font):
    c = Canvas(352, en, font)
    tr = c.tr
    c.title(
        5,
        14,
        "A",
        tr("示意  |  局部变化如何被遮挡", "Example  |  How an update is hidden"),
        550,
    )
    locations = [227, 414, 602]
    for i, desc in enumerate(
        [
            tr("初始", "Initial"),
            tr("裁掉 A 的前层", "Front of A clipped"),
            tr("隐藏 B", "B hidden"),
        ]
    ):
        x = locations[i]
        c.rect(x - 88, 34, 176, 25, PANEL, r=2)
        c.text(x, 46, f"{i}   {desc}", 12.7, INK, bold=True, width=164)
    for i, label in enumerate(
        [
            tr("分区 A 的键", "Key on A"),
            tr("分区 B 的键", "Key on B"),
            tr("A 的副本", "Copy of A"),
            tr("合成结果", "Composite"),
        ]
    ):
        x = 5
        y = 76 + i * 26
        c.text(x, y, label, 13, SLATE, "left")
        if i < 3:
            c.gridline(5, y + 13, 700, y + 13)
        for j, values in enumerate(
            [
                ("4", "2", "4", "2"),
                ("6", "2", "4", "2"),
                ("6", tr("背景", "empty"), "4", "4"),
            ]
        ):
            sx = locations[j]
            err = i == 2 and j > 0
            c.text(
                sx,
                y,
                values[i],
                14,
                RED if err or (i == 3 and j == 2) else (TEAL if i == 3 else INK),
                bold=i == 3 or err,
            )
    c.text(414 + 30, 128, tr("已过期", "stale"), 11.5, RED, "left")
    c.text(602 + 30, 154, tr("应为 6", "need 6"), 11.5, RED, "left")
    c.text(414 + 30, 154, tr("仍正确", "correct"), 11.5, TEAL, "left")
    c.path([(5, 178), (711, 178)], SLATE, 1)
    c.title(
        5,
        197,
        "B",
        tr(
            "REGIS II  |  高频故障回放",
            "REGIS II  |  Injected omission during rapid toggling",
        ),
        650,
    )
    d = data("stale_example").sort_values("frame")
    for j, x in enumerate(d.itertuples()):
        sx = 208 + j * 111
        c.text(sx, 228, tr("帧 ", "Frame ") + str(x.frame), 12.5, SLATE, bold=True)
        for i, (qty, fill, col) in enumerate(
            [
                (x.suppressed, OCHRE_BG, OCHRE),
                (x.stale, BLUE_BG, BLUE),
                (x.wrong_keys, RED_BG, RED),
            ]
        ):
            y = 257 + i * 32
            c.rect(sx - 52, y - 14, 104, 28, fill if qty else PANEL, r=1.5)
            if qty:
                c.rect(sx - 52, y + 11, 104 * qty / d.stale.max(), 3, col)
            c.text(sx, y - 1, qty, 13.4, col if qty else SLATE, bold=bool(qty))
    for j, t in enumerate(
        [
            tr("本帧漏传项", "Omitted updates"),
            tr("陈旧副本数", "Stale copies"),
            tr("错误键像素", "Wrong pixels"),
        ]
    ):
        c.text(6, 256 + j * 32, t, 13, INK, "left", True, 138)
    return c


def overview(en, font):
    c = Canvas(362, en, font)
    tr = c.tr
    c.title(
        5,
        15,
        "A",
        tr("各分区独立维护局部最小键", "Each partition maintains its own minimum key"),
        630,
    )

    def box(x, y, w, h, t, u, bg=BLUE_BG, edge=BLUE):
        c.rect(x, y, w, h, bg, edge, 0.96, 4)
        c.text(x + w / 2, y + 17, t, 14, edge, bold=True, width=w - 12)
        c.text(x + w / 2, y + h - 16, u, 12.4, INK, width=w - 10)

    flow = SLATE
    box(
        6,
        47,
        135,
        58,
        tr("上一帧局部键", "Local history"),
        tr("保留仍合格者", "Keep valid keys"),
        PANEL,
        SLATE,
    )
    box(
        176,
        47,
        173,
        58,
        tr("恢复旧键失效处", "Lost winner"),
        tr("清空失效键，标记图块", "Clear key, mark tile"),
        OCHRE_BG,
        OCHRE,
    )
    box(
        6,
        129,
        135,
        58,
        tr("本帧编辑", "Edits"),
        tr("阈值与显隐", "Clip or toggle"),
        PANEL,
        SLATE,
    )
    box(
        176,
        129,
        173,
        58,
        tr("检查新增竞争", "New candidates"),
        tr("阈值放宽或层重显", "Looser clip or reveal"),
        TEAL_BG,
        TEAL,
    )
    box(
        386,
        86,
        143,
        62,
        tr("合并入选簇", "Union of clusters"),
        tr("各簇只绘一次", "Rasterize once"),
    )
    box(
        564,
        86,
        147,
        62,
        tr("更新局部键", "Local minimum"),
        tr("保留键与新键取小", "Min with kept keys"),
    )
    c.path([(141, 76), (176, 76)], flow, 1.3, arrow=True)
    c.path([(141, 158), (176, 158)], flow, 1.3, arrow=True)
    c.path([(157, 158), (157, 88), (176, 88)], flow, 1.15, arrow=True)
    c.path([(349, 76), (366, 76), (366, 106), (386, 106)], OCHRE, 1.6, arrow=True)
    c.path([(349, 158), (366, 158), (366, 128), (386, 128)], TEAL, 1.6, arrow=True)
    c.path([(529, 117), (564, 117)], BLUE, 1.5, arrow=True)
    c.path([(637, 86), (637, 33), (73, 33), (73, 47)], BLUE, 1.1, "-.", True)
    c.text(539, 53, tr("下一帧局部历史", "Next local history"), 12.2, BLUE)
    c.gridline(5, 211, 711, 211)
    c.title(
        29, 230, "B", tr("远端分区同步到合成卡", "Remote updates and compositing"), 450
    )
    box(
        557,
        258,
        154,
        62,
        tr("比较完整键", "Compare full keys"),
        tr("含背景清除", "Include clears"),
        PANEL,
        SLATE,
    )
    box(
        383,
        258,
        142,
        62,
        tr("游程发送", "Encode runs"),
        tr("编号或清除标记", "IDs or clears"),
        OCHRE_BG,
        OCHRE,
    )
    box(
        198,
        258,
        153,
        62,
        tr("更新各卡副本", "Update replicas"),
        tr("按编号重算深度", "Rebuild depth"),
        TEAL_BG,
        TEAL,
    )
    box(
        6,
        258,
        160,
        62,
        tr("取最小键并着色", "Composite"),
        tr("本地与各远端取小", "Min over all GPUs"),
        BLUE_BG,
        BLUE,
    )
    c.path([(637, 148), (637, 258)], SLATE, 1.5, arrow=True)
    c.text(648, 191, tr("远端", "Remote"), 12.2, SLATE, "left")
    for a, b in [(557, 525), (383, 351), (198, 166)]:
        c.path([(a, 289), (b, 289)], SLATE, 1.5, arrow=True)
    c.path([(584, 148), (584, 200), (10, 200), (10, 246), (86, 246)], TEAL, 1.15)
    c.path([(86, 246), (86, 258)], TEAL, 1.15, arrow=True)
    c.text(476, 187, tr("合成卡自己的局部键", "Compositor's local key"), 12.2, TEAL)
    c.path([(311, 320), (311, 343), (232, 343), (232, 320)], TEAL, 1.1, "-.", True)
    c.text(
        323,
        343,
        tr("下一帧继续使用副本", "Retain replicas for the next frame"),
        12.1,
        TEAL,
        "left",
    )
    return c


def cache(en, font):
    c = Canvas(359, en, font)
    tr = c.tr
    c.title(
        5,
        15,
        "A",
        tr(
            "同一像素  |  旧胜者在本次编辑后失效",
            "One pixel  |  The old winner becomes ineligible",
        ),
        635,
    )
    c.text(6, 58, tr("键次序", "Key order"), 13, SLATE, "left", True)
    cols = [193, 286, 379, 472, 565]
    for i, x in enumerate(cols):
        c.rect(x - 44, 35, 88, 44, TEAL_BG if i == 4 else PANEL, r=2)
        c.text(x, 46, str(i + 1), 12.8, INK, bold=True)
        status = [
            tr("被裁掉", "Clipped"),
            tr("被裁掉", "Clipped"),
            tr("隐藏", "Hidden"),
            tr("隐藏", "Hidden"),
            tr("合格", "Eligible"),
        ][i]
        c.text(x, 66, status, 12, TEAL if i == 4 else SLATE, bold=i == 4)
    c.path([(616, 57), (700, 57)], SLATE, 1.1, arrow=True)
    c.text(657, 40, tr("由近及远", "Farther"), 11.8, SLATE)
    for j, (k, title, outcome) in enumerate(
        [
            (1, tr("单键", "One key"), tr("恢复", "Recover")),
            (4, tr("四槽前缀", "Top four"), tr("溢出恢复", "Recover")),
            (5, tr("带界有序表", "Sorted + H"), tr("读到第 5 项", "Read #5")),
        ]
    ):
        y = 105 + j * 42
        c.text(6, y, title, 13.2, INK, "left", True)
        for i, x in enumerate(cols):
            if i >= k:
                c.rect(x - 44, y - 15, 88, 30, WHITE, GRID, 0.85, 2, (0, (3, 2)))
                c.text(x, y, "–", 13, SLATE)
            else:
                col = TEAL if i == 4 else BLUE
                c.rect(x - 44, y - 15, 88, 30, TEAL_BG if i == 4 else BLUE_BG, r=2)
                c.text(x, y, f"k{i + 1}", 13.5, col, bold=True)
        c.text(664, y, outcome, 12.4, TEAL if j == 2 else OCHRE, bold=True, width=94)
    c.gridline(5, 223, 711, 223)
    c.title(
        5,
        241,
        "B",
        tr("前缀内无合格项时", "When the prefix has no eligible candidate"),
        610,
    )
    for i, (a, b, yes) in enumerate(
        [
            (tr("没有溢出", "No overflow"), tr("区间已查完", "List exhausted"), True),
            (
                tr("溢出且全区间最小值 > d", "Overflow, full min > d"),
                tr("全部候选都在裁剪面外", "Every candidate clipped"),
                True,
            ),
            (
                tr("溢出且全区间最小值 ≤ d", "Overflow, full min ≤ d"),
                tr("尾部仍可能合格", "Tail may still qualify"),
                False,
            ),
        ]
    ):
        x = 6 + 238 * i
        c.rect(x, 265, 231, 86, TEAL_BG if yes else OCHRE_BG, r=3)
        c.text(x + 115, 281, a, 13, INK, bold=True, width=215)
        c.text(x + 115, 306, b, 12.3, SLATE, width=215)
        c.text(
            x + 115,
            332,
            (
                tr("返回背景", "Return background")
                if yes
                else tr("标记图块，恢复几何", "Mark tile and recover")
            ),
            13.2,
            TEAL if yes else OCHRE,
            bold=True,
            width=215,
        )
    return c


def dwell(en, font):
    c = Canvas(302, en, font)
    tr = c.tr
    a = data("cache_trials")
    a = a[(a.batch == "height") & (a.zoom == 4)].sort_values("L")
    b = data("height_phases")
    z = b.groupby(["trace", "method"])[["start_sum", "update_sum", "total"]].mean()
    c.title(5, 14, "A", tr("整段耗时中位数（ms）", "Median replay time (ms)"))
    c.title(
        363,
        14,
        "B",
        tr("起始与更新累计均值（ms）", "Mean time by frame type (ms)"),
        318,
    )
    c.gridline(350, 7, 350, 291)
    xp = lambda L: 55 + 265 * np.log(L) / np.log(180)
    yp = lambda v: 257 - 182 * np.log(v / 80) / np.log(1250 / 80)
    for v in [100, 150, 200, 300, 500, 800, 1200]:
        y = yp(v)
        c.gridline(52, y, 324, y)
        c.text(44, y, v, 11.8, SLATE, "right")
    for x in a.L:
        c.text(xp(x), 268, x, 12, SLATE)
    c.text(
        187,
        289,
        tr("驻留帧数 L（双对数轴）", "Frames per view, L (log–log)"),
        12.6,
        SLATE,
    )
    for j, (k, label, col, m, at) in enumerate(
        [
            ("final", tr("单键", "1 key"), BLUE, "o", 9),
            ("sorted", tr("有序表", "Sorted"), OCHRE, "s", 103),
            ("sortedH", tr("有序表 + H", "Sorted + H"), TEAL, "D", 206),
        ]
    ):
        c.point(at + 6, 47, col, m, 6.6, WHITE if j == 1 else None)
        c.text(at + 17, 47, label, 12.5, col, "left", True)
        pts = [(xp(x), yp(v)) for x, v in zip(a.L, a[k], strict=True)]
        c.path(pts, col, 1.8, ["-", "--", "-"][j])
        for x, y in pts:
            c.point(x, y, col, m, 6.3, WHITE if j == 1 else None)
    for sx, color, name in [
        (419, OCHRE, tr("起始帧", "View starts")),
        (554, TEAL, tr("更新帧", "Edits")),
    ]:
        c.rect(sx, 41, 17, 11, color)
        c.text(sx + 25, 47, name, 12.3, color, "left", True)
    h = lambda val: 460 + val * 0.720
    for t in (0, 100, 200, 300):
        c.gridline(h(t), 68, h(t), 258)
        c.text(h(t), 270, t, 11.7, SLATE)
    for j, L in enumerate((5, 15, 60, 180)):
        cy = 88 + j * 49
        c.text(393, cy, str(L), 12.8, INK, "right", True)
        for k, name in enumerate((tr("单键", "1 key"), tr("有序 H", "Sort H"))):
            v = z.loc["z4d" + str(L), ("final", "sortedH")[k]]
            y = cy - 10 + k * 20
            c.text(452, y, name, 12, SLATE, "right")
            c.rect(h(0), y - 6, h(v.start_sum) - h(0), 12, OCHRE)
            c.rect(h(v.start_sum), y - 6, h(v.total) - h(v.start_sum), 12, TEAL)
            c.text(h(v.total) + 5, y, f"{v.total:.0f}", 11.6, INK, "left")
    c.text(384, 289, tr("L", "L"), 12.5, SLATE)
    c.text(573, 289, tr("360 帧合计，L ≥ 5", "360 frames in total, L ≥ 5"), 12.4, SLATE)
    return c


def pairs(en, font):
    c = Canvas(282, en, font)
    tr = c.tr
    d = data("contributions")
    c.text(5, 16, tr("  脚本", "  Script"), 13.4, INK, "left", True)
    c.text(148, 16, tr("联合较慢", "Slower"), 12.2, RED, "center", True)
    c.text(358, 16, tr("联合较快", "Faster with deltas"), 12.3, TEAL, bold=True)
    c.text(654, 16, tr("配对中位数", "Median"), 13, INK, bold=True)
    xp = lambda x: 184 + x * 51
    c.rect(136, 34, 48, 189, RED_BG)
    for v in range(9):
        x = xp(v)
        c.path([(x, 34), (x, 223)], INK if v == 0 else GRID, 1.3 if v == 0 else 0.7)
        c.text(x, 239, str(v), 12.4, SLATE)
    for j, (m, t) in enumerate(
        [
            ("REGIS", "slow"),
            ("REGIS", "medium"),
            ("REGIS", "rapid"),
            ("DGM", "slow"),
            ("DGM", "rapid"),
        ]
    ):
        sub = d[(d.model == m) & (d.trace == t)].sort_values("round")
        y = j * 38 + 53
        name = tr(
            {"slow": "低", "medium": "中", "rapid": "高"}[t],
            {"slow": "slow", "medium": "medium", "rapid": "rapid"}[t],
        )
        c.text(8, y, m + " " + name, 13.2, INK, "left", False, 118)
        vals = sub.inc_minus_final.to_numpy()
        med = np.median(vals)
        x = xp(med)
        c.path([(x, y - 15), (x, y + 15)], INK, 2.2)
        for v, offset in zip(vals, [-11, -6.6, -2.2, 2.2, 6.6, 11], strict=True):
            c.point(
                xp(v),
                y + offset,
                TEAL if v > 0 else RED,
                "o" if v > 0 else "s",
                5.2,
                WHITE,
            )
        c.text(654, y, f"{med:.3f}", 13.4, INK, bold=True)
        if j < 4:
            c.gridline(7, y + 19, 706, y + 19)
    c.text(
        369,
        266,
        tr(
            "仅重绘减联合的整段耗时（ms）",
            "Time difference per replay, incV minus final (ms)",
        ),
        13,
        SLATE,
    )
    return c


def cards(en, font):
    c = Canvas(294, en, font)
    tr = c.tr
    a = data("E2_264").query("method=='sortedH'").set_index(["case", "cards"])
    b = data("E2_scaling").query("method=='sortedH' and cards==4").set_index("case")
    c.title(5, 14, "A", tr("整段耗时中位数（ms）", "Median replay time (ms)"))
    c.title(
        366,
        14,
        "B",
        tr("单卡扩至四卡的平均节时（ms）", "Mean savings, 1 to 4 GPUs (ms)"),
        320,
    )
    c.gridline(352, 7, 352, 281)
    px = lambda v: 91 + v * 1.94
    bx = lambda v: 470 + v * 4.31
    marks = [(1, BLUE, "o"), (2, OCHRE, "s"), (4, TEAL, "D")]
    for j, (n, col, m) in enumerate(marks):
        x = 51 + j * 90
        c.point(x, 48, col, m, 6.4)
        c.text(
            x + 12,
            48,
            tr(f"{n} 卡", f"{n} GPU" + ("s" if n > 1 else "")),
            12.5,
            col,
            "left",
            True,
        )
    for sx, col, label in [
        (370, OCHRE, tr("起始", "Start")),
        (467, TEAL, tr("更新", "Edits")),
        (564, INK, tr("合计", "Net")),
    ]:
        if col == INK:
            c.point(sx + 5, 48, col, "D", 6, WHITE)
        else:
            c.rect(sx - 4, 42, 18, 11, col)
        c.text(sx + 22, 48, label, 12.5, col, "left", True)
    for v in [0, 30, 60, 90, 120]:
        c.gridline(px(v), 73, px(v), 241)
        c.text(px(v), 254, v, 11.9, SLATE)
    for v in [-20, -10, 0, 10, 20, 30, 40, 50]:
        x = bx(v)
        c.path([(x, 73), (x, 241)], INK if v == 0 else GRID, 1.1 if v == 0 else 0.7)
        c.text(x, 254, str(v).replace("-", "−"), 11.9, SLATE)
    for i, (case, name) in enumerate(
        [
            ("REGIS_medium", tr("中频", "Medium")),
            ("REGIS_s4d15", "4× / 15"),
            ("REGIS_s4d180", "4× / 180"),
        ]
    ):
        cy = 104 + 54 * i
        c.text(80, cy, name, 13, INK, "right", True, 76)
        xs = [px(a.loc[(case, n), "total"]) for n, _, _ in marks]
        c.path([(min(xs), cy), (max(xs), cy)], GRID, 2.1)
        for j, (n, col, m) in enumerate(marks):
            x = xs[j]
            y = cy + (j - 1) * 14
            c.path([(x, cy), (x, y)], col, 1.1)
            c.point(x, y, col, m, 6.1)
            val = a.loc[(case, n), "total"]
            c.text(
                x - 8 if val >= 98 else x + 8,
                y,
                f"{val:.1f}",
                11.5,
                col,
                "right" if val >= 98 else "left",
                True,
            )
        row = b.loc[case]
        for j, (val, col) in enumerate(
            [(row.start_mean_saving, OCHRE), (row.edit_mean_saving, TEAL)]
        ):
            y = cy + (-10 if j == 0 else 10)
            x = bx(val)
            c.rect(min(x, bx(0)), y - 6, abs(x - bx(0)), 12, col)
            c.text(
                x + (5 if val >= 0 else -5),
                y,
                f"{val:+.2f}".replace("-", "−"),
                11.6,
                col,
                "left" if val >= 0 else "right",
                True,
            )
        x = bx(row.total_mean_saving)
        c.point(x, cy, INK, "D", 6.8, WHITE)
        if i < 2:
            c.gridline(6, cy + 27, 707, cy + 27)
    c.text(204, 279, tr("REGIS II  |  180 帧", "REGIS II  |  180 frames"), 12.4, SLATE)
    c.text(
        533, 279, tr("负值表示四卡更慢", "Negative values favor one GPU"), 12.5, SLATE
    )
    return c


def losses(en, font):
    c = Canvas(415, en, font)
    tr = c.tr
    d = data("six_scores").set_index(["group", "zoom", "metric", "L"])
    legend = [
        ("0", PANEL, INK),
        ("(0, 1]", TEAL_BG, TEAL),
        ("(1, 10]", "#95d6c9", DARK),
        ("(10, 50]", "#f5d399", DARK),
        ("(50, 100]", "#c96730", WHITE),
        ("> 100", "#8f2e43", WHITE),
    ]
    c.text(6, 16, tr("损失 (%)", "Loss (%)"), 13.4, INK, "left", True)
    for j, (label, bg, fg) in enumerate(legend):
        x = 98 + j * 102
        c.rect(x, 4, 99, 26, bg, r=1)
        c.text(x + 49, 17, label, 12.4, fg, bold=True)
    c.text(6, 56, tr("相机", "View"), 12.6, SLATE, "left", True)
    c.text(81, 56, tr("指标", "Metric"), 12.6, SLATE, "left", True)
    cols = [1, 2, 5, 10, 15, 30, 45, 90]
    for j, L in enumerate(cols):
        c.text(179 + j * 70, 56, f"L={L}", 12.5, SLATE, bold=True)
    c.gridline(5, 70, 711, 70)
    for i, (group, zoom) in enumerate([("a", 1), ("b", 1), ("a", 4), ("b", 4)]):
        y = 86 + i * 84
        c.text(
            32,
            y + 26,
            tr("甲" if group == "a" else "乙", group.upper()) + f"  {zoom}×",
            13,
            INK,
            bold=True,
        )
        for k, (metric, name) in enumerate(
            [
                ("total", tr("整段", "Total")),
                ("p95", "P95"),
                ("peak", tr("最长", "Max")),
            ]
        ):
            c.text(81, y + k * 26, name, 12.8, INK, "left", k == 0)
            for j, L in enumerate(cols):
                loss = d.loc[(group, zoom, metric, L), "regret"]
                bin_id = np.searchsorted([0, 1, 10, 50, 100], loss, side="left")
                _, bg, fg = legend[bin_id]
                label = "0" if loss == 0 else ("<0.1" if loss < 0.1 else f"{loss:.1f}")
                c.rect(145 + j * 70, y + k * 26 - 12, 68, 24, bg)
                c.text(179 + j * 70, y + k * 26, label, 12.6, fg, bold=loss > 10)
        if i < 3:
            c.gridline(5, y + 68, 711, y + 68)
    return c


def reference(en, font):
    """Plot measurements directly from the archived RGBA array at each time."""
    import reduce_evidence as verified

    c = Canvas(163, en, font)
    for j, (t, name) in enumerate(
        [
            (0, c.tr("全部显示", "All layers shown")),
            (10, c.tr("隐藏 A、B", "Hide A, B")),
            (20, c.tr("隐藏 B、C、D", "Hide B, C, D")),
        ]
    ):
        rgba = verified.raw(
            verified.RESULTS / "revision" / ("z2e42" + str(t) + ".rgba.gz")
        )
        image = np.frombuffer(rgba, np.uint8).reshape((1080, 1920, 4))
        x = 3 + j * 240
        c.text(
            x + 117,
            13,
            c.tr("帧 ", "Frame ") + str(t) + "   " + name,
            13.4,
            INK,
            bold=True,
            width=231,
        )
        c.ax.imshow(
            image,
            extent=(x, x + 234, 158.625, 27),
            origin="upper",
            interpolation="nearest",
        )
    return c


BUILDERS = (stale, overview, cache, dwell, pairs, cards, losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Noto Sans CJK SC Regular .otf")
    parser.add_argument(
        "--output", type=Path, default=CH3 / "paper/figures"
    )
    parser.add_argument(
        "--vector", type=Path, help="export vector SVGs to zh and en subfolders"
    )
    parser.add_argument(
        "--preview", type=Path, help="optional overview-size PNGs for inspection"
    )
    parser.add_argument("--language", choices=["both", "zh", "en"], default="both")
    parser.add_argument(
        "--skip-frames",
        action="store_true",
        help="omit the plot of archived reference buffers",
    )
    args = parser.parse_args()
    builders = BUILDERS if args.skip_frames else (reference, *BUILDERS)
    if args.language != "en" and (not args.font or not args.font.is_file()):
        parser.error(
            "Pass --font /path/to/NotoSansCJKsc-Regular.otf for Chinese figures."
        )
    mpl.rcParams.update(
        {"svg.fonttype": "path", "svg.hashsalt": "c3r2", "axes.unicode_minus": True}
    )
    for lang in ["zh", "en"] if args.language == "both" else [args.language]:
        en = lang == "en"
        out = (args.output / "en") if en else args.output
        for builder in builders:
            c = builder(en, args.font)
            c.save(
                builder.__name__,
                out,
                args.vector / lang if args.vector else None,
                args.preview / lang if args.preview else None,
            )
        print(f"{lang}: {len(builders)} figures in {out}")


if __name__ == "__main__":
    main()
