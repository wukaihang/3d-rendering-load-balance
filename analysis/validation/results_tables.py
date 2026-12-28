"""Rebuild bilingual table bodies from the compact results and check their four editions."""

import argparse
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / "results/tables/validation"
ZH = ("中文稿", "第三章")
SUP = ("补充材料", "第三章配套附录")
EN = ("英文稿",)
ALL = (*ZH, *SUP, *EN)


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def table(header, rows, labels=1):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"

    lines = [line(header), line(["---"] * labels + ["---:"] * (len(header) - labels))]
    for r in rows:
        if len(r) != len(header):
            raise ValueError((header, r))
        lines.append(line(r))
    return "\n".join(lines)


def render(english=False):
    a = read("E5_scores").query("scope=='all' and rule=='strict'")
    o = {}

    def words(zh, en):
        return (en if english else zh).split("|")

    def add(key, headers, rows, labels=1):
        o[key] = table(headers, rows, labels)

    names = words(
        "单卡 sortedH|四卡 final|四卡二选一|四卡六方法|四卡八方法|全部 24 项",
        "1 GPU, sortedH|4 GPUs, final|4 GPUs, two|4 GPUs, six|4 GPUs, eight|All 24",
    )
    first = a.query("metric=='total'").set_index("strategy")
    rows = []
    for name, k in zip(
        names, ("fixed1", "fixed4", "pair4", "six4", "eight4", "all"), strict=True
    ):
        x = first.loc[k]
        rows.append(
            [
                name,
                int(x["first"]),
                int(x.within_1),
                int(x.within_5),
                f"{x.mean_pct:.2f}",
                f"{x.mean_ms:.3f}",
                f"{x.worst_pct:.2f}",
            ]
        )
    add(
        "choices",
        words(
            "可选配置|命中|≤1%|≤5%|平均 %|平均 ms|最差 %",
            "Candidates|Best|≤1%|≤5%|Mean %|Mean ms|Worst %",
        ),
        rows,
    )
    rows = []
    by = read("E5_regions").query("metric=='total'").set_index("model")
    cam = read("E5_cameras").query("metric=='total'").set_index(["model", "camera"])
    for model in ["REGIS", "G1", "G2"]:
        x = by.loc[model]

        def hits(c, m=model):
            return str(int(cam.loc[(m, c), "first"])) + "/12"

        rows.append(
            [
                "REGIS II" if model == "REGIS" else model,
                hits("P"),
                hits("Q"),
                f"{x['first']:.0f}/24",
                f"{x.within_5:.0f}/24",
                f"{x.mean_pct:.3f}",
                f"{x.worst_pct:.2f}",
            ]
        )
    add(
        "regions",
        words(
            "模型或窗口|P 命中|Q 命中|总命中|≤5%|平均 %|最差 %",
            "Input|P best|Q best|Best|≤5%|Mean %|Worst %",
        ),
        rows,
    )
    x = a.query("strategy=='all'").set_index("metric")
    rows = []
    for label, metric in zip(
        words(
            "逐帧求和|连续回放|P95|P99|最长帧", "Frame sum|Continuous|P95|P99|Maximum"
        ),
        ["total", "wall", "p95", "p99", "peak"],
        strict=True,
    ):
        d = x.loc[metric]
        rows.append(
            [
                label,
                int(d["first"]),
                int(d.within_5),
                int(d.twice),
                f"{d.mean_pct:.2f}",
                f"{d.mean_ms:.3f}",
                f"{d.worst_pct:.2f}",
            ]
        )
    add(
        "metric",
        words(
            "评价量|命中|≤5%|超两倍|平均 %|平均 ms|最差 %",
            "Metric|Best|≤5%|>2×|Mean %|Mean ms|Worst %",
        ),
        rows,
    )
    budget = read("E5_budget").set_index(["budget", "limit_ms", "limit_GB"])
    rows = []
    for name, t, g in zip(
        words(
            "不限|1 ms|2 ms|5 ms|2 GB|2.5 GB|3 GB|5 ms 与 2.5 GB",
            "None|1 ms|2 ms|5 ms|2 GB|2.5 GB|3 GB|5 ms and 2.5 GB",
        ),
        [0, 1, 2, 5, 0, 0, 0, 5],
        [0, 0, 0, 0, 2, 2.5, 3, 2.5],
        strict=True,
    ):
        d = budget.loc[("peak" if t else "none", t, g)]
        rows.append(
            [
                name,
                int(d.no_feasible),
                int(d.false_reject),
                int(d.overrun),
                int(d.valid),
                int(d["first"]),
                f"{d.mean_pct:.2f}" if d.valid else "—",
            ]
        )
    add(
        "cap",
        words(
            "上限|无解|误拒|超限|合格|合格且最快|平均 %",
            "Caps|None feasible|Missed|Exceeded|Valid|Best|Mean %",
        ),
        rows,
    )
    if english:
        return o

    x = read("E3_extension")
    rows = []
    for label, df in (
        ("甲", x[x.trace.str.startswith("a")]),
        ("乙", x[x.trace.str.startswith("b")]),
        ("合计", x),
    ):
        rows.append(
            [
                label,
                len(df),
                int((df.best6 == df.choice).sum()),
                int((df.best8 == df.choice).sum()),
                int(df.best8.eq("V").sum()),
                int(df.best8.eq("listH").sum()),
                f"{df.gap_pct.mean():.3f}",
                f"{df.gap_pct.max():.3f}",
            ]
        )
    add(
        "ext",
        [
            "相机",
            "条件",
            "六法命中",
            "八法命中",
            "V 第一",
            "listH 第一",
            "平均差 %",
            "最大差 %",
        ],
        rows,
    )
    rows = []
    for x in read("E5_decisions").itertuples():
        rows.append(
            [
                f"{x.zoom}×",
                x.L,
                x.all,
                x.eight4,
                x.first,
                x.within_5,
                f"{x.mean_pct:.2f}",
                f"{x.worst_pct:.2f}",
            ]
        )
    add(
        "decisions",
        ["倍率", "驻留", "联合预选", "四卡八法", "命中", "≤5%", "平均 %", "最差 %"],
        rows,
        4,
    )
    rows = []
    for x in read("E5_exceed_2ms").sort_values(["model", "L"]).itertuples():
        rows.append(
            [
                x.model,
                x.L,
                f"{x.cards}/{x.method}",
                int(x.feasible),
                x.over_rounds,
                x.over_frames,
                f"{x.peak:.3f}",
                f"{x.worst_peak:.3f}",
            ]
        )
    add(
        "bad",
        ["窗口", "驻留", "预选", "可行数", "超限轮", "超限帧", "最长帧", "全程最大"],
        rows,
        3,
    )
    rows = []
    info = read("E5_information").set_index("group")
    for title, k in zip(
        ("倍率与驻留", "再加相机", "改加模型或窗口"),
        ("zoom_L", "camera", "model"),
        strict=True,
    ):
        v = info.loc[k]
        rows.append(
            [
                title,
                int(v.groups),
                72 // int(v.groups),
                f"{v.mean_floor_pct:.3f}",
                int(v.hits_at_floor),
                int(v.max_hits),
            ]
        )
    add(
        "bound",
        ["可用信息", "组数", "每组条件", "最低损失 %", "此时命中", "最多命中"],
        rows,
    )
    f = read("E1_layers")
    rows = []
    for t, sub in f.groupby("target_fraction_center"):
        for k, title in (("none", "全显"), ("low", "低覆盖"), ("high", "高覆盖")):
            d = sub[sub["mask"] == k].iloc[0]
            rows.append(
                [
                    f"{t:.0%}",
                    title,
                    int(d.cases),
                    f"{d.S_pct:.2f}",
                    f"{d.Q_pct:.2f}",
                    f"{d.list_pct:.2f}",
                    f"{d.sorted_pct:.2f}",
                    f"{d.QH / 1e6:.2f}",
                ]
            )
    add(
        "layers",
        [
            "中心",
            "隐藏",
            "条件",
            "S/F %",
            "S/Q %",
            "无序节时 %",
            "有序节时 %",
            "剩余百万次",
        ],
        rows,
        2,
    )
    rows = []
    for (az, alpha), sub in read("E1_controls").groupby(["az", "alpha"]):
        rows.append(
            [
                f"{az}°",
                f"{alpha:.2f}",
                f"{sub.S_pct.median():.2f}",
                f"{sub.Q_pct.median():.2f}",
                f"{sub.list_pct.median():.2f}",
                f"{sub.sorted_pct.median():.2f}",
                int(sub.sorting_ms.gt(0).sum()),
            ]
        )
    add(
        "normal",
        [
            "方位",
            "法向参数",
            "S/F %",
            "S/Q %",
            "无序节时 %",
            "有序节时 %",
            "仅排序胜数",
        ],
        rows,
        2,
    )
    rows = []
    for length, sub in read("E5_bound").groupby("L"):
        rows.append(
            [
                length,
                f"{sub.S_Q.median():.2f}",
                f"{sub.list_pct.median():.2f}",
                f"{sub.sorted_pct.median():.2f}",
                int(sub.list_ms.gt(0).sum()),
                int(sub.sorted_ms.gt(0).sum()),
                int(sub.sorted_wins.sum()),
            ]
        )
    add(
        "dwell",
        [
            "驻留",
            "S/Q %",
            "无序节时 %",
            "有序节时 %",
            "无序胜组",
            "有序胜组",
            "有序胜轮",
        ],
        rows,
    )
    return o


def apply(text, english=False):
    for k, data in render(english).items():
        marker = f"R3_{k.upper()}"
        before = f"<!-- auto {marker} -->"
        after = f"<!-- end {marker} -->"
        text = text.replace("{{" + k + "}}", before + "\n" + after)
        text = re.sub(
            re.escape(before) + ".*?" + re.escape(after),
            lambda m, b=before, a=after, d=data: f"{b}\n\n{d}\n\n{a}",
            text,
            flags=re.DOTALL,
        )
    return text


def verify(folder):
    for stem in ALL:
        text = (folder / (stem + ".md")).read_text()
        en = stem in EN
        if stem in ZH or en:
            keys = set(render(True))
        else:
            keys = set(render()) - set(render(True))
        if text != apply(text, en) or any(
            text.count(body) != 1 for k, body in render(en).items() if k in keys
        ):
            raise ValueError("Check tables in " + stem)
        print(stem, len(keys), "tables OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "paper")
    verify(parser.parse_args().folder)
