"""Table blocks for the chapter revision, layered on top of the original frozen tables."""

import argparse
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "paper"
CASES = ["REGIS_slow", "REGIS_medium", "REGIS_rapid", "DGM_slow", "DGM_rapid"] + [
    f"REGIS_s{z}d{d}" for z in (1, 4) for d in (1, 15, 180)
]
NAMES = dict(
    zip(
        CASES,
        ["REGIS 低", "REGIS 中", "REGIS 高", "DGM 低", "DGM 高"]
        + [f"{z}× / {d}" for z in (1, 4) for d in (1, 15, 180)],
        strict=True,
    )
)


def data(name):
    return pd.read_csv(HERE.parents[1] / "results/tables/diagnostics" / (name + ".csv"))


def fmt(x, p=2):
    if pd.isna(x):
        return "—"
    return f"{x:.{p}f}".replace("-", "−")


def pct(x):
    return fmt(x) + "%"


def comma(n):
    return f"{n:,}"


def table(head, rows):
    headers = head.split("|")

    def line(items):
        if len(items) != len(headers):
            raise ValueError((head, items))
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join(
        [
            line(headers),
            "|---|" + "---:|" * (len(headers) - 1),
            *[line(items) for items in rows],
        ]
    )


def render():
    out = {}
    primary = data("primary")
    row = {
        k: []
        for k in ("WIRE6", "FACT6", "TAIL6", "SPEED", "ELAPSED", "START", "MINIMA")
    }
    for x in primary.itertuples():
        name = NAMES[x.model + "_" + x.trace]
        row["WIRE6"].append(
            [
                name,
                fmt(x.V_MB),
                fmt(x.DU_MB),
                fmt(x.final_MB),
                pct(x.byte_pct),
                fmt(x.extra_ms),
                pct(x.extra_pct),
                f"{fmt(x.worst, 3)} 至 {fmt(x.best, 3)}",
                f"{x.wins}/6",
            ]
        )
        row["FACT6"].append(
            [
                name,
                pct(x.inc_pct),
                fmt(x.redraw_mean, 3),
                fmt(x.protocol_mean, 3),
                fmt(x.net_mean, 3),
                fmt(x.interaction, 3),
                f"{x.redraw_wins}/6",
            ]
        )
        row["TAIL6"].append(
            [
                name,
                fmt(x.p50, 0),
                f"{fmt(x.inc95, 0)} / {fmt(x.p95, 0)}",
                fmt(x.p99, 0),
                fmt(x.peak, 0),
                *[fmt(a, 0) for a in (x.start, x.back, x.switch)],
                f"{fmt(x.incV_fps, 0)} / {fmt(x.final_fps, 0)}",
            ]
        )
    out["WIRE6"] = table(
        "脚本|V 或仅重绘 MB|DU MB|编号差分 MB|较 V 少传|节时 ms|降幅|范围 ms|更快",
        row["WIRE6"],
    )
    out["FACT6"] = table(
        "脚本|仅重绘较 V|重绘分摊|协议与布局分摊|合计|交互项|重绘较大", row["FACT6"]
    )
    out["TAIL6"] = table(
        "脚本|P50|P95 仅重绘 / 联合|P99|最大|换视图|回退|切换|连续仅重绘 / 联合",
        row["TAIL6"],
    )
    out["FAULT"] = table(
        "脚本|更新帧|漏传项|出错帧|错误键像素帧|错误颜色像素帧",
        [
            [
                NAMES[x.input.upper() + "_" + x.trace],
                x.frames,
                x.omitted,
                x.wrong_frames,
                comma(x.wrong_key_pixels),
                comma(x.color_pixels),
            ]
            for x in data("visibility").itertuples()
            if x.input in ("regis", "dgm")
        ],
    )
    h = data("cache_trials")
    f = h[(h.batch == "height") & (h.zoom == 4)].sort_values("L")
    out["DWELL4"] = table(
        "驻留|单键|有序|有序 H|单键起始|单键更新|有序 H 起始|有序 H 更新",
        [
            [
                x.L,
                fmt(x.final),
                fmt(x.sorted),
                fmt(x.sortedH),
                *[fmt(q, 3) for q in (x.single_B, x.single_U, x.bound_B, x.bound_U)],
            ]
            for x in f.itertuples()
        ],
    )
    labels = {"query": "荷兰 HD", "query4k": "荷兰 4K", "geoquery": "瑞士 HD"}
    out["CROSS4"] = table(
        "输入|驻留|单键|无序|无序 H|有序|有序 H|H 缩短有序时间",
        [
            [
                labels[x.batch],
                x.L,
                *[fmt(q) for q in (x.final, x.list, x.listH, x.sorted, x.sortedH)],
                f"{int(x.sort_win)}/6",
            ]
            for k in labels
            for x in h[(h.batch == k) & (h.zoom == 4)].sort_values("L").itertuples()
        ],
    )
    counts = data("E2分区核对")
    checks = counts.groupby("coarse").sum(numeric_only=True)
    total = checks.loc[1, "F"]
    visits = []
    for n in (1, 2, 4):
        t = checks.loc[min(n, 2)]
        q = t.Q + (t.added_Q if n == 4 else 0)
        s = t.S + (t.added_S if n == 4 else 0)
        visits.append([n, *[comma(int(x)) for x in (total, total - s, q, q - s)]])
    out["VISIT4"] = table("卡数|无序|无序 H|有序|有序 H", visits)
    s = data("scaling")
    for j, title, ref in [
        ("V", "完整绘制", "V"),
        ("incV", "仅重绘", "final"),
        ("final", "联合", "final"),
    ]:
        line = [title, ref]
        for k in (2, 4):
            q = s[(s.method == j) & (s.cards == k)]
            if len(q) != 9:
                raise ValueError((j, k))
            line.extend(
                [
                    f"{q.speed.min():.2f}–{q.speed.max():.2f}",
                    f"{100 * q.eff.min():.1f}%–{100 * q.eff.max():.1f}%",
                ]
            )
        row["SPEED"].append(line)
    out["SPEED"] = table(
        "路径|单卡参照|双卡加速比|双卡效率|四卡加速比|四卡效率", row["SPEED"]
    )
    med = data("E2_264").set_index(["case", "cards", "method"])
    p = data("E2_pairs").set_index(["case", "metric"])
    fastest = data("E2_best").set_index(["case", "metric", "within"])
    speed = data("E2_scaling").set_index(["case", "cards", "method"])
    for c in CASES:
        name = NAMES[c]
        a = p.loc[(c, "total")]
        b = p.loc[(c, "peak")]
        row["ELAPSED"].append(
            [
                name,
                fmt(a.one),
                fmt(a.four),
                f"{fmt(a.paired_ms)} [{fmt(a.p25)}, {fmt(a.p75)}]",
                f"{int(a.one_wins)}/24",
                fmt(b.one, 3),
                fmt(b.four, 3),
            ]
        )
        x = speed.loc[(c, 4, "sortedH")]
        t = med.loc[(c, 1, "sortedH")]
        u = med.loc[(c, 4, "sortedH")]
        row["START"].append(
            [
                name,
                fmt(t.total),
                fmt(med.loc[(c, 2, "sortedH")].total),
                fmt(u.total),
                fmt(x.same_speed, 3),
                fmt(x.start_mean_saving),
                fmt(x.edit_mean_saving) if not pd.isna(u.U) else "—",
                fmt(x.total_mean_saving),
            ]
        )
        line = [name]
        for n in (1, 2, 4):
            best = fastest.loc[(c, "total", n)]
            line.append(f"{best.method} {fmt(best.value)}")
        for metric in ("total", "peak"):
            best = fastest.loc[(c, metric, 0)]
            line.append(
                f"{int(best.cards)} / {best.method}"
                + (f" {fmt(best.value, 3)}" if metric == "peak" else "")
            )
        row["MINIMA"].append(line)
    out["ELAPSED"] = table(
        "脚本或倍率 / L|单卡 H|四卡单键|配对差 [P25, P75]|单卡胜|单卡最长|四卡最长",
        row["ELAPSED"],
    )
    out["START"] = table(
        "输入|单卡|双卡|四卡|四卡加速比|起始节时|更新节时|合计节时", row["START"]
    )
    out["MINIMA"] = table(
        "输入|单卡最快|双卡最快|四卡最快|整段最优|最长帧最优及耗时", row["MINIMA"]
    )
    b = data("E2_budgets")
    r = []
    for t, name in [("medium", "中频"), ("s4d180v213", "4× / 180")]:
        for ms, gb in [(0, 0), (1, 0), (2, 0), (0, 2.0), (0, 2.5)]:
            v = b[
                (b.model == "REGIS") & (b.trace == t) & (b.ms == ms) & (b.gb == gb)
            ].iloc[0]
            r.append(
                [
                    name,
                    ms or "不限",
                    gb or "不限",
                    v.feasible,
                    f"{int(v.cards)} / {v.method}" if v.feasible else "无",
                    fmt(v.total),
                    fmt(v.max_ms, 3),
                    fmt(v.observed / 1e9, 3),
                ]
            )
    out["BOUNDS24"] = table(
        "输入|帧上限|显存上限|可行数|卡数 / 方法|整段 ms|最慢帧 ms|单卡 GB", r
    )
    labels = ["逐帧求和", "连续回放", "P95", "P99", "最大帧时"]
    out["SCORE5"] = table(
        "指标|等于最小值|相差至多 1%|超过两倍|平均损失|最大损失|最差条件",
        [
            [
                name,
                f"{x.best}/32",
                f"{x.near}/32",
                f"{x.twice}/32",
                fmt(x.mean, 3) + "%",
                pct(x.worst),
                x.example,
            ]
            for name, x in zip(labels, data("six_metrics").itertuples(), strict=True)
        ],
    )
    six = data("six_rounds").groupby(["trace", "method"]).median(numeric_only=True)
    ex = []
    for t in ("b4d10", "a4d15"):
        for j in ("finalC", "sortedH"):
            x = six.loc[(t, j)]
            ex.append(
                [
                    t,
                    j,
                    fmt(x.total),
                    fmt(x.wall),
                    *[fmt(x[k], 3) for k in ("start", "U", "p95", "p99", "peak")],
                ]
            )
    out["FAILURES"] = table("条件|方法|整段|连续|起始均值|更新均值|P95|P99|最大", ex)
    return out


def supplementary():
    out = {}
    a = data("split_parts")
    rows = []
    for part, lab in [("all", "全部"), ("edit", "更新"), ("initial", "首帧")]:
        for n, y in a[a.part == part].groupby("coarse"):
            rows.append(
                [
                    lab,
                    f"{n}→{2 * n}",
                    *[
                        comma(y[k].sum())
                        for k in (
                            "extra_hit",
                            "extra_rejected",
                            "extra_bound",
                            "delta_sortedH",
                            "from_local",
                            "from_remote",
                        )
                    ],
                ]
            )
    out["SPLIT"] = table(
        "范围|卡数|新增胜者|新增拒绝|新增排除|访问净增|转远端|远端拆分", rows
    )
    rows = []
    d = data("root_bounds")
    for n in (2, 4):
        for part, desc in [("all", "全部"), ("edit", "更新")]:
            x = d[(d.cards == n) & (d.part == part)]
            vals = x.groupby(["model", "trace"])[
                ["base", "payload_saving", "bytes_min", "bytes_max"]
            ].max()
            total = vals.sum()
            rows.append(
                [
                    n,
                    desc,
                    int((vals.bytes_max > 0).sum()),
                    *map(comma, total),
                    pct(total.bytes_max / total.base * 100),
                ]
            )
    out["ROOT"] = table("卡数|范围|上界为正|原字节|仅载荷可省|下界|上界|上界比例", rows)
    rows = []
    for y in data("endpoint_transfer").query("method == 'sortedH'").itertuples():
        rows.append(
            [
                f"{y.zoom}×",
                f"{y.coarse}→{y.fine}",
                fmt(y.fine_B - y.coarse_B, 4),
                fmt(y.fine_U - y.coarse_U, 4),
                fmt(y.crossing, 1) if y.crossing >= 1 else "无",
                fmt(y.predicted_saving),
                fmt(y.actual_saving),
            ]
        )
    out["TRANSFER"] = table(
        "倍率|卡数|起始变化|更新变化|交叉帧数|估计节时|实测差值", rows
    )
    return out


def update(path, blocks, write):
    old = path.read_text()
    text = old
    for tag, body in blocks.items():
        name = "R2_" + tag
        section = (
            "<!-- auto " + name + " -->\n\n" + body + "\n\n<!-- end " + name + " -->"
        )
        pattern = "<!-- auto " + name + " -->.*?<!-- end " + name + " -->"
        text, n = re.subn(
            pattern, lambda m, section=section: section, text, flags=re.DOTALL
        )
        if n != 1:
            raise ValueError(name)
    if old != text:
        if not write:
            raise ValueError("Stale revision tables")
        path.write_text(text)
    print(len(blocks), "additional source tables verified")


def apply(write=False):
    update(DOC / "中文稿.md", render(), write)
    update(DOC / "补充材料.md", supplementary(), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    apply(p.parse_args().write)
