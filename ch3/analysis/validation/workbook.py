"""Produce a filterable, portable Excel review workbook. Requires XlsxWriter."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import csv
import math
from datetime import datetime
from statistics import mean

import xlsxwriter

HERE = Path(__file__).resolve().parents[2]
D = R("results/tables/validation")
INK = "#142F42"
TEAL = "#006B68"
PALE = "#E8F4F2"
GRAY = "#506A7B"
ORANGE = "#A13B22"
BLUE = "#30648A"


def read(name, **filters):
    with (D / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        return [
            r
            for r in csv.DictReader(src)
            if all(r[a] == str(b) for a, b in filters.items())
        ]


def percent(x):
    return float(x) / 100 if x != "" else None


def number(x):
    return float(x) if x != "" else None


def key(r):
    return (
        ["REGIS", "G1", "G2"].index(r["model"]),
        r["trace"][3],
        int(r["zoom"]),
        int(r["L"]),
    )


def model(r):
    return r["model"] if r["model"] != "REGIS" else "REGIS II"


def choice(r, pre=""):
    return (
        r[pre + "cards"] + "/" + r[pre + "method"] if r[pre + "cards"] != "0" else "—"
    )


def cap(r):
    t, g = r["limit_ms"], r["limit_GB"]
    return (
        ("全程 " if r["budget"] == "peak" else "起始 ") + t + " ms"
        if t != "0"
        else "不限",
        g + " GB" if g != "0" else "不限",
    )


def titlemetric(r):
    return {
        "total": "整段",
        "wall": "连续",
        "p95": "P95",
        "p99": "P99",
        "peak": "最长帧",
    }[r["metric"]]


def inputrow(r):
    return [model(r), r["trace"][3], int(r["zoom"]), int(r["L"])]


def textfmt(wb, **options):
    return wb.add_format(
        {
            "font_name": "Microsoft YaHei",
            "font_size": 10,
            "font_color": INK,
            "valign": "vcenter",
        }
        | options
    )


def book(dest):
    wb = xlsxwriter.Workbook(
        dest,
        {
            "strings_to_urls": False,
            "strings_to_formulas": False,
            "use_future_functions": True,
        },
    )
    wb.set_properties(
        {
            "title": "第三章正式验证 · 结果核对",
            "author": "第三章研究资料",
            "created": datetime(2026, 12, 28),
        }
    )
    heading = textfmt(
        wb, bg_color=INK, font_color="white", font_size=15, bold=True, indent=1
    )
    sub = textfmt(
        wb, font_size=10, bg_color="#EEF4F7", font_color=GRAY, text_wrap=True, indent=1
    )
    head = textfmt(
        wb, font_color="white", bg_color=TEAL, bold=True, align="center", text_wrap=True
    )
    formats = {
        "t": "",
        "n": "#,##0",
        "r": "0.000",
        "d": "0.00",
        "p": "0.00%;[Red]-0.00%;0.00%",
        "f": "0.000%;[Red]-0.000%;0.000%",
        "g": "0.0000",
        "s": '0"×"',
    }
    styles = [
        {
            k: textfmt(
                wb,
                num_format=v or "General",
                bg_color=c,
                align="left" if k == "t" else "right",
                indent=1,
            )
            for k, v in formats.items()
        }
        for c in ("#FFFFFF", "#F2F6F8")
    ]
    hit = textfmt(wb, font_color=TEAL, bg_color="#D7F0ED", bold=True)
    fail = textfmt(wb, font_color=ORANGE, bg_color="#FDE3D9", bold=True)
    link = textfmt(wb, bold=True, font_color=BLUE, underline=True, indent=1)
    warn = textfmt(wb, bg_color="#FFEFD7", font_color="#894725", indent=1)
    intro = wb.add_worksheet("导读")
    intro.hide_gridlines(2)
    intro.set_tab_color(INK)
    intro.set_zoom(90)
    intro.set_column(0, 0, 20)
    intro.set_column(1, 1, 16)
    intro.set_column(2, 2, 17)
    intro.set_column(3, 3, 18)
    intro.set_column(4, 4, 17)
    intro.set_column(5, 5, 16)
    intro.set_column(6, 6, 17)
    intro.set_column(7, 7, 17)
    intro.set_row(0, 36)
    intro.merge_range(0, 0, 0, 7, "第三章  /  正式验证结果核对", heading)
    intro.set_row(1, 34)
    intro.merge_range(
        1,
        0,
        1,
        7,
        "E5 由 3 个模型或窗口、2 组相机、2 档倍率和 6 档驻留构成。每个条件实测 24 项配置，每项 24 轮。表中时间单位为 ms，设备用量为十进制 GB。",
        sub,
    )
    titles = [
        "评估范围",
        "条件数",
        "整段命中",
        "损失 ≤1%",
        "损失 ≤5%",
        "平均损失",
        "最差损失",
        "平均多用 ms",
    ]
    intro.write_row(3, 0, titles, head)
    intro.set_row(3, 28)
    allrows = sorted(read("E5_primary", metric="total"), key=key)
    for i, (tag, lo, hi) in enumerate(
        [
            ("REGIS II", 0, 24),
            ("G1", 24, 48),
            ("G2", 48, 72),
            ("瑞士两窗口", 24, 72),
            ("全体", 0, 72),
        ]
    ):
        row = i + 4
        intro.set_row(row, 23)
        intro.write(row, 0, tag, styles[i % 2]["t"])
        data = allrows[lo:hi]
        val = [float(r["loss_pct"]) / 100 for r in data]
        ran = "'留出72'!$K$5:$K$76"
        gab = ran.replace("$K", "$J")
        field = ran.replace("$K", "$A")
        term = f'"{["REGIS II", "G1", "G2", "<>REGIS II", "*"][i]}"'
        for j, (formula, result, style) in enumerate(
            [
                (f"COUNTIF({field},{term})", len(val), "n"),
                (f"COUNTIFS({field},{term},{ran},0)", val.count(0), "n"),
                (
                    f'COUNTIFS({field},{term},{ran},"<=0.01")',
                    sum(v <= 0.01 for v in val),
                    "n",
                ),
                (
                    f'COUNTIFS({field},{term},{ran},"<=0.05")',
                    sum(v <= 0.05 for v in val),
                    "n",
                ),
                (f"AVERAGEIF({field},{term},{ran})", mean(val), "f"),
                (f"MAXIFS({ran},{field},{term})", max(val), "p"),
                (
                    f"AVERAGEIF({field},{term},{gab})",
                    mean(float(r["extra_ms"]) for r in data),
                    "r",
                ),
            ],
            1,
        ):
            intro.write_formula(row, j, "=" + formula, styles[i % 2][style], result)
    intro.merge_range(
        10,
        0,
        10,
        7,
        "按输入等权，损失以该输入 24 项实测中位数的最小值为分母。冻结选择只读倍率与驻留，共 12 个决策输入。G1 和 G2 共用来源栅格。",
        sub,
    )
    intro.set_row(10, 32)
    intro.merge_range(
        11,
        0,
        11,
        7,
        "表内可使用筛选。导读始终汇总各组全部轨迹。浅橙色表示损失超过 5% 或筛选失败。空值表示该指标没有有效样本。",
        warn,
    )
    intro.set_row(11, 24)
    contents = []

    def sheet(
        name,
        description,
        note,
        headers,
        widths,
        kinds,
        rows,
        fix=2,
        highlight="",
        formula=None,
        tab=TEAL,
    ):
        titles = headers.split("|")
        check = len(titles) == len(widths) == len(kinds)
        if not check or not rows:
            raise ValueError((name, len(titles), len(widths), len(kinds)))
        contents.append((name, description, len(rows)))
        ws = wb.add_worksheet(name)
        ws.set_tab_color(tab)
        ws.hide_gridlines(2)
        ws.set_zoom(85)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.repeat_rows(0, 3)
        ws.set_paper(9)
        ws.set_margins(0.28, 0.28, 0.45, 0.43)
        ws.set_footer("&L第三章正式验证     /     " + name + "&R&P / &N")
        for i, width in enumerate(widths):
            ws.set_column(i, i, width)
        ws.set_row(0, 33)
        ws.merge_range(0, 0, 0, len(titles) - 1, description, heading)
        ws.set_row(1, 36)
        ws.merge_range(1, 0, 1, len(titles) - 1, note, sub)
        ws.set_row(2, 22)
        ws.write_url("A3", "internal:'导读'!A1", link, "返回导读")
        ws.set_row(3, 29)
        ws.write_row(3, 0, titles, head)
        ws.freeze_panes(4, fix)
        ws.autofilter(3, 0, len(rows) + 3, len(titles) - 1)
        for i, r in enumerate(rows):
            if len(r) != len(titles):
                raise ValueError((name, r))
            ws.set_row(i + 4, 20)
            for c, (v, k) in enumerate(zip(r, kinds, strict=True)):
                st = styles[i % 2][k]
                if formula and c in formula and v is not None:
                    ws.write_formula(
                        i + 4, c, "=" + formula[c].replace("@", str(i + 5)), st, v
                    )
                elif isinstance(v, float) and not math.isfinite(v):
                    raise ValueError(v)
                else:
                    ws.write(i + 4, c, v, st)
        for field in highlight.split():
            seg = field + "5:" + field + str(len(rows) + 4)
            ws.conditional_format(
                seg,
                {
                    "type": "formula",
                    "criteria": f"=AND(ISNUMBER({field}5),{field}5=0)",
                    "format": hit,
                },
            )
            ws.conditional_format(
                seg,
                {
                    "type": "formula",
                    "criteria": f"=AND(ISNUMBER({field}5),{field}5>0.05)",
                    "format": fail,
                },
            )
        return ws

    base = "模型或窗口|相机|倍率|驻留帧数"
    prefix = [16, 10, 10, 12]
    rows = [
        inputrow(r)
        + [
            choice(r),
            choice(r, "oracle_"),
            float(r["predicted"]),
            float(r["S"]),
            float(r["O"]),
            float(r["extra_ms"]),
            percent(r["loss_pct"]),
            r["trace"],
        ]
        for r in allrows
    ]
    sheet(
        "留出72",
        "01  /  逐条件预选与实测最优",
        "卡数/方法。预估只用 E2 端点。最优按逐帧耗时和的 24 轮中位数排名。浅绿为命中，浅橙为损失超过 5%。差和损失可在公式栏复核。",
        base + "|预选|实测最优|预估整段|预选实测|最短整段|多用 ms|相对损失|轨迹",
        prefix + [16, 16, 14, 14, 14, 14, 14, 17],
        "ttsn" + "ttrrrrpt",
        rows,
        4,
        "K",
        {9: "H@-I@", 10: "J@/I@"},
    )
    order = {
        "fixed1": "单卡 sortedH",
        "fixed4": "四卡 final",
        "pair4": "四卡二选一",
        "six4": "四卡六方法",
        "eight4": "四卡八方法",
        "all": "全部 24 项",
    }
    m = read("E5_scores", scope="all", rule="strict")
    rows = [
        [
            order[r["strategy"]],
            titlemetric(r),
            int(r["first"]),
            int(r["within_0.5"]),
            int(r["within_1"]),
            int(r["within_2"]),
            int(r["within_5"]),
            int(r["twice"]),
            percent(r["mean_pct"]),
            float(r["mean_ms"]),
            percent(r["worst_pct"]),
            r["worst_case"],
        ]
        for r in sorted(
            m,
            key=lambda d: (
                list(order).index(d["strategy"]),
                ["total", "wall", "p95", "p99", "peak"].index(d["metric"]),
            ),
        )
    ]
    sheet(
        "方法与目标",
        "02  /  六种候选范围和五项评价量",
        "每行 72 个条件，同一预选用五项不同目标评价。分母为当行目标在 24 项中的最优值。超两倍的门槛为损失严格大于 100%。",
        "候选范围|评价量|命中|≤0.5%|≤1%|≤2%|≤5%|超两倍|平均损失|多用 ms|最大损失|最大损失条件",
        [19, 15, 11, 10, 10, 10, 10, 11, 15, 14, 15, 24],
        "ttnnnnnnprpt",
        rows,
    )
    rows = [
        [int(r["zoom"]), int(r["L"])]
        + [r[k] for k in order]
        + [
            int(r["first"]),
            int(r["within_5"]),
            percent(r["mean_pct"]),
            percent(r["worst_pct"]),
        ]
        for r in read("E5_decisions")
    ]
    sheet(
        "冻结选择",
        "03  /  12 组无预算决策",
        "前六种策略共用 24 项实测参照。最后四列只评联合预选，每行对应六个条件。重复路径规则与严格最小规则返回相同决定。",
        "倍率|驻留|固定单卡|固定四卡|四卡二选一|四卡六法|四卡八法|联合预选|命中|≤5%|平均损失|最差损失",
        [14, 10, 15, 15, 16, 15, 15, 16, 10, 10, 15, 15],
        "snttttttnnpp",
        rows,
    )
    bd = read("E5_budget")
    rows = [
        [
            *cap(r),
            *[
                int(r[k])
                for k in (
                    "conditions",
                    "possible",
                    "no_feasible",
                    "abstain",
                    "false_reject",
                    "overrun",
                    "valid",
                    "first",
                )
            ],
            percent(r["mean_pct"]),
            percent(r["worst_pct"]),
        ]
        for r in bd
    ]
    sheet(
        "预算28",
        "04  /  所有帧时与显存预算",
        "帧时检查 24 轮全部相关帧，显存取三个独立进程中最高的每卡观测值。仅合格项参与耗时统计。无解、误拒、超限和合格相加为 72。",
        "帧时上限|每卡上限|全体|有解|无解|拒选|误拒|超限|合格|合格且最快|平均损失|最大损失",
        [18, 14, 10, 10, 10, 10, 10, 10, 10, 14, 16, 16],
        "ttnnnnnnnnpp",
        rows,
        2,
        tab=BLUE,
    )
    rows = [
        inputrow(r)
        + [
            choice(r),
            int(r["feasible"]),
            int(r["over_rounds"]),
            int(r["over_frames"]),
            int(r["over_starts"]),
            int(r["longest_run"]),
            float(r["peak"]),
            float(r["worst_peak"]),
            choice(r, "oracle_"),
        ]
        for r in sorted(read("E5_exceed_2ms"), key=key)
    ]
    sheet(
        "超限7",
        "05  /  2 ms 下全部七个超限条件",
        "不设显存上限。最长帧取每轮最大值的中位数。全程最大来自全部 4,320 帧。超限帧均为视图起始帧。最后一列给出实测可行且整段最快的方案。",
        base
        + "|预选|可行数|超限轮|超限帧|其中起始|最长连续帧|最长帧|全程最大|可行最优",
        prefix + [15, 11, 11, 11, 12, 14, 13, 14, 16],
        "ttsntnnnnnrrt",
        rows,
        4,
        tab=BLUE,
    )
    rows = []
    for r in read("E5_budget_cases"):
        status = next(
            n
            for k, n in [
                ("valid", "合格"),
                ("overrun", "超限"),
                ("false_reject", "误拒"),
                ("no_feasible", "无解"),
            ]
            if r[k] == "True"
        )
        rows.append(
            inputrow(r)
            + [
                *cap(r),
                choice(r),
                status,
                int(r["feasible"]),
                choice(r, "oracle_"),
                number(r["S"]),
                number(r["O"]),
                percent(r["loss_pct"]),
            ]
        )
    ws = sheet(
        "预算明细",
        "06  /  72 条轨迹与 28 组预算的逐项判定",
        "共 2,016 行。超限时仍展示选中方案的耗时，损失留空。实测可行集为空时不填最优时间。可按帧时、显存、状态组合筛选。",
        base
        + "|帧时上限|每卡上限|预选|状态|可行数|可行最优|预选耗时|最优耗时|相对损失",
        prefix + [17, 14, 16, 12, 12, 16, 13, 13, 15],
        "ttsnttttntrrp",
        rows,
        4,
        "M",
        tab=BLUE,
    )
    for word in ("超限", "误拒"):
        ws.conditional_format(
            "H5:H2020",
            {"type": "text", "criteria": "containing", "value": word, "format": fail},
        )
    rows = []
    for r in sorted(read("E5_configs"), key=key):
        rows.append(
            inputrow(r)
            + [
                int(r["cards"]),
                r["method"],
                *[
                    number(r[k])
                    for k in (
                        "total",
                        "wall",
                        "p95",
                        "p99",
                        "peak",
                        "worst_peak",
                        "worst_start_max",
                        "gpu_GB",
                    )
                ],
                r["trace"],
            ]
        )
    sheet(
        "配置1728",
        "07  /  E5 全部候选的直接观测",
        "先按轨迹和配置逐轮统计，再取中位数。全程最大、起始最大取 24 轮内最大值。显存采用独立进程采样。",
        base + "|卡数|方法|整段|连续|P95|P99|最长帧|全程最大|起始最大|每卡 GB|轨迹",
        prefix + [10, 14, 13, 13, 11, 11, 12, 13, 13, 13, 16],
        "ttsnnt" + "rrrrrrrgt",
        rows,
        4,
        tab=BLUE,
    )
    rows = []
    for r in read("E1_controls"):
        rows.append(
            [
                r["trace"],
                int(r["az"]),
                float(r["alpha"]),
                float(r["target_fraction_center"]),
                {"high": "高覆盖", "low": "低覆盖", "none": "全显"}[r["mask"]],
                int(r["Q"]),
                int(r["S"]),
                int(r["QH"]),
                percent(r["Q_pct"]),
                percent(r["list_pct"]),
                percent(r["sorted_pct"]),
                int(r["sorted_wins"]),
                float(r["sorted"]),
                float(r["sortedH"]),
            ]
        )
    sheet(
        "控制90",
        "08  /  E1 等几何保留率对照",
        "Q、S、Q−S 分别为 179 帧更新的有序访问、裁剪排除长度和剩余访问。节时是 8 轮逐对比较的中位数，独立整段中位数含起始。",
        "轨迹|方位|法向参数|比例中心|隐藏|Q|S|Q−S|访问减少|无序节时|有序节时|有序胜轮|有序 ms|加 H 后 ms",
        [16, 10, 12, 13, 12, 20, 20, 18, 14, 14, 14, 13, 14, 15],
        "tndptnnnpppnrr",
        rows,
        3,
        formula={7: "F@-G@", 8: "G@/F@"},
        tab=ORANGE,
    )
    rows = []
    for r in sorted(read("E5_bound"), key=key):
        rows.append(
            inputrow(r)
            + [
                int(r["cards"]),
                percent(r["S_Q"]),
                percent(r["list_pct"]),
                percent(r["sorted_pct"]),
                int(r["sorted_wins"]),
                *[
                    float(r[k])
                    for k in (
                        "sorted_ms",
                        "sorted_start_ms",
                        "sorted_edits_ms",
                        "sorted_gap_ms",
                    )
                ],
            ]
        )
    sheet(
        "下界216",
        "09  /  E5 重建频率与下界耗时",
        "正值表示启用 H 更快。配对差中位数用于判断整段胜负，三列均值用于相加分解。逻辑访问计入 180 帧。",
        base
        + "|卡数|访问减少|无序节时|有序节时|有序胜轮|有序配对差|起始差均值|更新差均值|整段差均值",
        prefix + [10, 14, 14, 14, 12, 16, 16, 16, 16],
        "ttsnnpppnrrrr",
        rows,
        4,
        formula={12: "K@+L@"},
        tab=ORANGE,
    )
    rows = []
    for r in read("E3_extension"):
        rows.append(
            [
                r["trace"],
                int(r["zoom"]),
                int(r["L"]),
                r["choice"],
                r["best6"],
                r["best8"],
                float(r["time6"]),
                float(r["time8"]),
                float(r["selected_ms"]),
                percent(r["six_loss"]),
                percent(r["eight_loss"]),
                percent(r["gap_pct"]),
            ]
        )
    sheet(
        "旧相机32",
        "10  /  E3 旧相机同批扩展",
        "四卡 8 轮。用原选择与新测量的两个方法集合比较。原 27/32 保持历史计时，不能与这 32 个条件相加。",
        "轨迹|倍率|驻留|原选择|六法最优|八法最优|六法最快|八法最快|所选耗时|六法损失|八法损失|最优差距",
        [15, 10, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14],
        "tsntttrrrfff",
        rows,
        3,
        formula={9: "I@/G@-1", 10: "I@/H@-1", 11: "G@/H@-1"},
        tab=ORANGE,
    )
    rows = []
    for r in read("E5_groups"):
        if r["group"] == "both":
            continue
        rows.append(
            [
                {
                    "zoom_L": "倍率与驻留",
                    "camera": "再加相机",
                    "model": "改加模型或窗口",
                }[r["group"]],
                int(r["zoom"]),
                int(r["L"]),
                r["model"] or "全部",
                r["camera"] or "全部",
                int(r["n"]),
                choice(r, "best_"),
                percent(r["floor_pct"]),
                int(r["hits_at_floor"]),
                int(r["max_hits"]),
            ]
        )
    sheet(
        "共同选择",
        "11  /  事后诊断 · 共用输入时的最低损失",
        "每组强制选择同一配置后最小化平均相对损失。最多命中独立最大化。结果用过留出计时，无法作为新规则的留出分数。",
        "分组信息|倍率|驻留|模型或窗口|相机|组内条件|损失最低配置|最低损失|此时命中|最多命中",
        [22, 12, 10, 17, 12, 14, 19, 17, 14, 14],
        "tsnttntfnn",
        rows,
        3,
        tab=GRAY,
    )
    rows = []
    for r in read("E5_matched"):
        rows.append(
            [
                {
                    "regions": "荷兰与瑞士",
                    "windows": "瑞士两窗口",
                    "cameras": "同模型换相机",
                }[r["contrast"]],
                int(r["zoom"]),
                int(r["L"]),
                r["first_model"],
                r["first_camera"],
                r["second_model"],
                r["second_camera"],
                choice(r, "joint_"),
                "相同" if r["same_best"] == "True" else "不同",
                percent(r["min_joint_loss"]),
            ]
        )
    sheet(
        "等大小配对",
        "12  /  事后诊断 · 每次只取两个条件",
        "固定倍率与驻留，改变相机或输入。每对两条件各占一半。模型或窗口在配对间重复出现，不能视为互相独立的样本。",
        "对照|倍率|驻留|第一模型|相机一|第二模型|相机二|最佳共用配置|最优项|最低损失",
        [22, 12, 11, 16, 12, 16, 12, 21, 13, 15],
        "tsnttttttf",
        rows,
        3,
        tab=GRAY,
    )
    rows = []
    for r in read("E5_loo"):
        rows.append(
            [
                int(r["omitted"]),
                int(r["first"]),
                int(r["near5"]),
                int(r["stable"]),
                percent(r["mean_pct"]),
                percent(r["zoom_L"]),
                percent(r["camera"]),
                percent(r["model"]),
            ]
        )
    sheet(
        "删轮复核",
        "13  /  事后诊断 · 每次共同删去一轮",
        "每次同时删除所有配置的同一序号，不调整预选。最优未变指剩余 23 轮的最优与原 24 轮一致。末三列均为组内下界。",
        "删去轮次|命中|损失 ≤5%|最优未变|平均损失|倍率与驻留|再加相机|改加模型或窗口",
        [16, 14, 16, 16, 17, 20, 18, 23],
        "nnnnffff",
        rows,
        2,
        tab=GRAY,
    )
    rows = []
    for r in read("E5_memory_screen"):
        rows.append(
            [
                model(r),
                r["trace"],
                float(r["limit_GB"]),
                int(r["original_retained"]),
                int(r["feasible"]),
                int(r["retained"]),
                int(r["retained_feasible"]),
                int(r["missed"]),
                int(r["missed_lists"]),
                int(r["infeasible_retained"]),
                number(r["best_ms"]),
                number(r["best_retained_feasible_ms"]),
                percent(r["gap_pct"]),
            ]
        )
    sheet(
        "模型字节数",
        "14  /  事后诊断 · 替换开发端模型占用",
        "只替换模型占用，保留其余开发端开销。每行核对 24 项候选。最后一列为剩余可行项中的最小耗时相对原可行集最优项的损失。冻结选择和分数不变。",
        "模型或窗口|轨迹|上限 GB|原筛选保留|实测可行|替换后保留|保留且可行|错删|错删完整表|保留但超限|原最优 ms|剩余最优 ms|最优差距",
        [15, 17, 12, 15, 12, 15, 15, 10, 15, 15, 14, 16, 14],
        "ttdnnnnnnnrrp",
        rows,
        3,
        tab=GRAY,
    )
    intro.merge_range(13, 0, 13, 7, "工作表索引  /  单击左侧名称进入明细", head)
    intro.set_row(13, 25)
    for i, (tag, title, n) in enumerate(contents, 14):
        intro.set_row(i, 23)
        intro.write_url(i, 0, "internal:'" + tag + "'!A1", link, tag)
        intro.merge_range(i, 1, i, 6, title, styles[i % 2]["t"])
        intro.write(i, 7, f"{n:,} 行", styles[i % 2]["t"])
    intro.set_row(28, 32)
    intro.merge_range(
        28,
        0,
        28,
        7,
        "E1 考察裁剪下界 H。E2 为开发校准。E3 扩大旧输入上的候选集。E4 的设备采样独立于正式计时。E5 为新相机与新窗口验证。原件依据 results/validation 的本地封存清单。",
        sub,
    )
    intro.freeze_panes(4, 1)
    intro.set_paper(9)
    intro.fit_to_pages(1, 1)
    wb.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    book(p.parse_args().out)
