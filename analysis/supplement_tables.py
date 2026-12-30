"""CPU verification and paired summaries for the two supplementary experiments."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from statistics import median, quantiles

from supplement_design import COUNTS, METHODS, REDRAW, ROUNDS, SLOTS, require

PIXELS = 1920 * 1080
PAIRS = {
    "S1": [("tiles", "final"), ("fullID", "tiles"), ("fullID", "final"), ("V", "final")],
    "S2": [("PPLL", "PPLL-H"), ("list", "listH"), ("sorted", "sortedH")],
}
STAGES = [
    "seed",
    "raster",
    "fill",
    "sort",
    "minimum",
    "build",
    "query",
    "recovery",
    "pack",
    "d2h",
    "h2d",
    "decode",
    "merge",
    "mark",
    "clear",
]


def read(path):
    with path.open(newline="") as stream:
        return list(csv.reader(stream))


def positive(x, allow_zero=False):
    v = float(x)
    require(math.isfinite(v) and (v >= 0 if allow_zero else v > 0), f"invalid time {x}")
    return v


def same(mapping, key, value, label):
    require(mapping.setdefault(key, value) == value, f"{label} at {key}")


def references(design, case):
    with (design / (case.suite + "_reference.csv")).open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["block"] == case.block]
    require(len(rows) == 180 * 4, f"incomplete reference: {case.block}")
    for j, r in enumerate(rows):
        require((int(r["frame"]), int(r["gpu"])) == divmod(j, 4), "reference order")
    return rows


def verify_reference(case, ref, row):
    """Match the current frame to the archived input before aggregating any counters."""
    m = row["method"]
    if case.suite == "S1":
        fields = {"live": "live", "changed": "changed"}
        # E2 had no tiles arm. At a view reset all methods do the same full draw.
        if m != "tiles" or int(row["frame"]) % 60 == 0:
            baseline = "final" if m == "final" else "V"
            fields.update({k: baseline + "_" + k for k in REDRAW})
    else:
        fields = {k: k for k in COUNTS}
        fields["visits"] = {"PPLL": "list", "PPLL-H": "listH"}.get(m, m)
    for key, source in fields.items():
        if row[key] != ref[source]:
            raise ValueError(
                f"{case.block} {m} frame {row['frame']} GPU {row['gpu']} "
                f"{key}={row[key]}, expected {ref[source]} from {ref['source']}"
            )


def verify_visits(design, case, work):
    with (design / "expected_visits.csv").open() as stream:
        (expected,) = (r for r in csv.DictReader(stream) if r["block"] == case.block)
    for m in METHODS["S2"]:
        w = work[m]
        ref = {"PPLL": "list", "PPLL-H": "listH"}.get(m, m)
        require(
            w["visits"] == int(expected[ref])
            and w["pruned_length"] == int(expected["skipped"])
            and max(w["slots_" + str(g)] for g in range(4)) == int(expected["peak_slots"]),
            f"unexpected candidate visits or pool size: {case.block} {m}",
        )


def verify_block(folder, design, case, host, pilot=False):
    """Check all five logs, including row order, before accepting any frame time."""
    prefix = [case.suite, host, case.model, case.block, case.trace]
    order = read(design / (case.suite + "_order.csv"))[1:]
    first = [row for row in order if row[1] == "1"]
    if pilot:
        order = first
    require(
        {r[3] for r in first} == set(METHODS[case.suite])
        and len(order) == len(first) * (1 if pilot else ROUNDS[case.suite]),
        "rotation size",
    )

    def rows(kind):
        data = read(folder / ("run." + kind + ".csv"))
        header = data.pop(0)
        require(len(header) == len(set(header)), "duplicate columns")
        for r in data:
            require(r[:5] == prefix and len(r) == len(header), f"{case.block} {kind} identity")
            yield r, dict(zip(header, r, strict=True))

    def arm(treatment, run):
        _, _, slot, method, cards = treatment
        return [run, "1", slot, cards, method]

    cameras = read(design / (case.block + ".camera.csv"))
    require([r[5:] for r, _ in rows("input")] == cameras and len(cameras) == 180, "camera or edit mismatch")
    events = [r[1] for r in cameras]
    require(
        [i for i, e in enumerate(events) if e == "start"] == ([0, 60, 120] if case.suite == "S1" else [0]),
        "view resets",
    )
    tables = case.suite == "S2"
    reference = references(design, case)
    by_gpu, candidates, traffic, payload, visits = {}, {}, {}, Counter(), {}
    work = {m: Counter() for m in METHODS[case.suite]}
    stages = defaultdict(float)
    expected = [(a, i, g) for a in first for i in range(180) for g in range(4)]
    for kind, run in (("audit", "0"), ("stage", "-1")):
        for (r, x), (a, i, g) in zip(rows(kind), expected, strict=True):
            m = a[3]
            require(r[5:12] == arm(a, run) + [str(i), str(g)], f"{kind} order")
            start = events[i] == "start"
            if kind == "stage":
                for field in STAGES:
                    value = positive(x[field], True)
                    k = (m, i, field)
                    stages[k] = max(stages[k], value)
                if m == "tiles" and not start:
                    require(
                        abs(float(x["mark"]) + float(x["clear"]) - float(x["seed"])) < 0.001,
                        "tile stage accounting",
                    )
                continue
            require(
                x["local"] == x["global_key"] == x["color"] == "0"
                and x["remote"] == ("0" if g and m != "V" else "NA"),
                "pixel or replica audit",
            )
            verify_reference(case, reference[4 * i + g], x)
            live, changed = int(x["live"]), int(x["changed"])
            require(
                0 <= live <= PIXELS and 0 <= changed <= PIXELS and (i or live == changed),
                "local counts or warmup leak",
            )
            same(by_gpu, (i, g), (live, changed), "different local updates")
            if g:
                payload[m, i] += live * 8 if m == "V" else changed * 4
            if not start:
                for field in REDRAW:
                    require(int(x[field]) >= 0, field)
                    work[m][field] += int(x[field])
                if m == "tiles":
                    require(0 <= int(x["unchanged_marked"]) <= int(x["dirty_tiles"]) <= 2040, "tile marks")
                    work[m]["unchanged"] += int(x["unchanged_marked"])
            if tables:
                v = {field: int(x[field]) for field in (*COUNTS, "visits")}
                require(
                    min(v.values()) >= 0
                    and v["active"] <= PIXELS
                    and v["found"] == live
                    and v["active"] == v["pruned"] + v["hidden"] + live
                    and v["pruned_length"] + v["hidden_length"] + v["found_length"] == v["F"]
                    and live <= v["eligible"] <= v["inside"] <= v["F"] <= int(x["pool_capacity"]) == SLOTS,
                    "candidate accounting",
                )
                same(candidates, (i, g), [v[k] for k in COUNTS], "candidate mismatch")
                same(candidates, ("view", g), v["F"], "rebuilt or filtered table")
                visits[m, i, g] = v["visits"]
                work[m]["visits"] += v["visits"]
                work[m]["pruned_length"] += v["pruned_length"]
                work[m]["table_bytes"] = max(work[m]["table_bytes"], int(x["table_bytes"]))
                work[m]["slots_" + str(g)] = v["F"]
                work[m]["bytes_" + str(g)] = int(x["table_bytes"])
    if tables:
        for i in range(180):
            for g in range(4):
                v = dict(zip(COUNTS, candidates[i, g], strict=True))
                for base, alt in PAIRS["S2"]:
                    a, b = visits[base, i, g], visits[alt, i, g]
                    require(
                        a - b == v["pruned_length"]
                        and v["found"] <= b <= a <= v["F"]
                        and (base == "sorted" or a == v["F"]),
                        "unexplained visits",
                    )
        verify_visits(design, case, work)

    rounds = []
    frames = rows("frames")
    for (r, wall), a in zip(rows("wall"), order, strict=True):
        m, j = a[3], a[1]
        tag = arm(a, j)
        require(r[5:10] == tag and wall["global_key"] == wall["color"] == "0", "continuous output")
        ms, wire, update_wire = [], 0, 0
        for i, event in enumerate(events):
            r, x = next(frames)
            start = event == "start"
            phase = "wait" if m == "V" else "update" if not start and m in ("tiles", "final") else "delta"
            require(
                r[5:11] == tag + [str(i)] and x["event"] == event and x["phase"] == phase,
                f"frame order or path {tag} {i}",
            )
            require(
                x["global_key"] == x["color"] == x["grow"] == x["fallback"] == "0"
                and int(x["build"]) == int(tables and start),
                "invalid image, allocation or build",
            )
            packet = tuple(int(x[k]) for k in ("payload", "index_bytes", "control"))
            pixels = payload[m, i] // (8 if m == "V" else 4)
            require(
                packet[0] == payload[m, i]
                and 8 * ((pixels + 31) // 32) <= packet[1] <= min(8 * pixels, 12 * PIXELS)
                and packet[1] % 8 == 0
                and packet[2] == 24,
                "payload, index or control bytes",
            )
            same(traffic, (m == "V", i), packet, "unequal wire protocol")
            wire += sum(packet)
            if not start:
                update_wire += sum(packet)
            ms.append(positive(x["ms"]))
        # The renderer logs six decimals in ms. Equal sums must stay ties across frame orders.
        starts = round(math.fsum(t for t, e in zip(ms, events) if e == "start"), 6)
        total = round(math.fsum(ms), 6)
        rounds.append(
            {
                "block": case.block,
                "method": m,
                "round": int(j),
                "slot": int(a[2]),
                "total_ms": total,
                "start_ms": starts,
                "update_ms": round(total - starts, 6),
                "peak_ms": max(ms),
                "continuous_ms": positive(wall["wall_ms"]),
                "wire_bytes": wire,
                "update_wire_bytes": update_wire,
            }
        )
    require(next(frames, None) is None, "extra timed frame")
    for (m, i, field), value in stages.items():
        group = "start" if events[i] == "start" else "update"
        work[m][group + "_" + field + "_ms"] += value
    return rounds, work


def percent(a, b):
    return 100 * (a - b) / a if a else "NA"


def summarize(case, rounds, work):
    """Only take quantiles after forming within-round differences."""
    methods, pairs, deltas = [], [], []
    by_method = {
        m: sorted((r for r in rounds if r["method"] == m), key=lambda r: r["round"])
        for m in METHODS[case.suite]
    }
    for m, runs in by_method.items():
        require([r["round"] for r in runs] == list(range(1, ROUNDS[case.suite] + 1)), "incomplete rounds")
        stats = {
            k: median(r[k] for r in runs)
            for k in (
                "total_ms",
                "start_ms",
                "update_ms",
                "peak_ms",
                "continuous_ms",
                "wire_bytes",
                "update_wire_bytes",
            )
        }
        w = work[m]
        stats["unchanged_marked_pct"] = (
            100 * w["unchanged"] / w["dirty_tiles"] if m == "tiles" and w["dirty_tiles"] else "NA"
        )
        methods.append(
            dict(
                block=case.block,
                method=m,
                **stats,
                visits=w["visits"] if case.suite == "S2" else "NA",
                table_bytes=w["table_bytes"] if case.suite == "S2" else "NA",
                **{k: w[k] for k in REDRAW},
                **{k: w[k] for k in sorted(w) if k.endswith("_ms")},
            )
        )
    for base, alt in PAIRS[case.suite]:
        rows = []
        for a, b in zip(by_method[base], by_method[alt], strict=True):
            start = b["start_ms"] - a["start_ms"]
            update = a["update_ms"] - b["update_ms"]
            total = a["total_ms"] - b["total_ms"]
            require(abs(update - start - total) < 1e-7, "time decomposition")
            rows.append(
                {
                    "block": case.block,
                    "baseline": base,
                    "method": alt,
                    "round": a["round"],
                    "extra_start_ms": start,
                    "saved_update_ms": update,
                    "saved_ms": total,
                    "saving_pct": percent(a["total_ms"], b["total_ms"]),
                    "continuous_pct": percent(a["continuous_ms"], b["continuous_ms"]),
                }
            )
        deltas.extend(rows)
        q1, mid, q3 = quantiles([r["saving_pct"] for r in rows], n=4, method="inclusive")
        pairs.append(
            dict(
                block=case.block,
                baseline=base,
                method=alt,
                rounds=len(rows),
                wins=sum(r["saved_ms"] > 0 for r in rows),
                ties=sum(r["saved_ms"] == 0 for r in rows),
                q1_pct=q1,
                saving_pct=mid,
                q3_pct=q3,
                visit_reduction_pct=percent(work[base]["visits"], work[alt]["visits"]),
                **{
                    k: median(r[k] for r in rows)
                    for k in ("extra_start_ms", "saved_update_ms", "saved_ms", "continuous_pct")
                },
            )
        )
    return methods, pairs, deltas


def verify_memory(path, job, case, method, repeat, design, expected_wire, work):
    """Check cold-process accounting independently of the shared timing workspace."""
    snapshots, live, peak = {}, [0] * 4, [0] * 4
    pinned = peak_pinned = frames = wire = 0
    events = read(design / (case.block + ".camera.csv"))
    for kind, name, part, frame, *r in read(path):
        require(name == job, "mixed resource jobs")
        if kind == "A":
            gpu, host, add, size = map(int, r[:4])
            require(0 <= gpu < 4 and host in (0, 1) and add in (0, 1) and size > 0, "allocation")
            change = size if add else -size
            if host:
                pinned += change
                peak_pinned = max(peak_pinned, pinned)
            else:
                live[gpu] += change
                peak[gpu] = max(peak[gpu], live[gpu])
            require(live[gpu] == int(r[7]) >= 0 and pinned == int(r[8]) >= 0, "allocation ledger")
        elif kind == "F":
            require(
                part == "0"
                and int(frame) == frames
                and r[:2] == [case.trace, events[frames][1]]
                and float(r[3]) == 0
                and r[4] == "0",
                "memory trajectory or growth",
            )
            positive(r[2])
            frames += 1
            wire += int(r[5])
        else:
            require(kind == "R" and len(r) == 20, "bad snapshot")
            phase, gpu = r[0], int(r[1])
            require((phase, gpu) not in snapshots and 0 <= gpu < 4, "duplicate snapshot")
            require(
                int(r[5]) == live[gpu]
                and int(r[6]) == peak[gpu]
                and int(r[8]) == pinned
                and int(r[9]) == peak_pinned,
                "inconsistent peaks",
            )
            snapshots[phase, gpu] = r
    require(
        frames == 180
        and wire == expected_wire
        and len(snapshots) == 20
        and not any(live)
        and not pinned
        and all(peak),
        "incomplete memory process",
    )
    records = []
    for g in range(4):
        context, setup, first, last, released = (
            snapshots[s, g] for s in ("context", "setup", "first", "last", "released")
        )
        slots, capacity, minimum = map(int, first[14:17])
        require(
            first[5:] == last[5:]
            and capacity == SLOTS
            and slots == work["slots_" + str(g)]
            and int(setup[15]) == SLOTS
            and minimum == (4 * PIXELS if method.endswith("H") else 0)
            and int(first[12]) + minimum == work["bytes_" + str(g)],
            "reserved or active table size",
        )
        stride = 20 if method.startswith("PPLL") else 16
        require(
            int(first[19]) == int(first[5]) - (capacity - slots) * stride and int(released[4]) >= peak[g],
            "resource peak or unused capacity",
        )
        records.append(
            {
                "block": case.block,
                "method": method,
                "repeat": repeat,
                "gpu": g,
                "peak_device_bytes": int(released[4]),
                "peak_allocated_bytes": peak[g],
                "context_bytes": int(context[3]),
                "peak_pinned_host_bytes": peak_pinned,
                "slots": slots,
                "capacity": capacity,
                "table_bytes": int(first[12]) + minimum,
                "minimum_bytes": minimum,
                "scan_scratch_bytes": int(first[13]),
                "used_allocation_bytes": int(first[19]),
            }
        )
    return records


def manuscript_tables(tables):
    """Render only checked, full-length measurements. Retain all signed pairs."""
    lines = [
        "# 第三章四卡补充实验",
        "",
        (
            "逐帧墙钟求和与连续回放分列。耗时单位为 ms，时间和节时率分别取轮间中位数。"
            "节时率按同轮基线计算，正值表示待测方法更快。方括号给出第 25 与第 75 百分位数，"
            "描述同一轨迹多轮计时的波动。获胜轮数只计严格更快的轮次。"
        ),
        "",
    ]
    for suite, title in (("S1", "重绘范围"), ("S2", "裁剪下界")):
        methods = [x for x in tables["methods"] if x["block"].startswith(suite + "_")]
        if not methods:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| 条件 | 基线 → 待测 | 整段节时率（%） | 获胜轮数 | 平局轮数 | 连续节时率（%） |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for x in tables["pairs"]:
            if x["block"].startswith(suite + "_"):
                lines.append(
                    f"| {x['block']} | {x['baseline']} → {x['method']} | "
                    f"{x['saving_pct']:.2f} [{x['q1_pct']:.2f}, {x['q3_pct']:.2f}] | "
                    f"{x['wins']}/{x['rounds']} | {x['ties']} | {x['continuous_pct']:.2f} |"
                )
        if suite == "S2":
            lines.extend(
                [
                    "",
                    (
                        "首帧包括建表和首次查询。以下三项时间差分别取同轮差值的中位数，"
                        "逐轮恒等式可在 paired_rounds.csv 中复核。"
                    ),
                    "",
                    "| 条件 | 启用下界 | 访问减少率（%） | 首帧增时 | 后 179 帧节时 | 整段节时 |",
                    "|---|---|---:|---:|---:|---:|",
                ]
            )
            for x in tables["pairs"]:
                if x["block"].startswith("S2_"):
                    rate = x["visit_reduction_pct"]
                    rate = f"{rate:.2f}" if rate != "NA" else rate
                    lines.append(
                        f"| {x['block']} | {x['method']} | {rate} | {x['extra_start_ms']:.3f} | "
                        f"{x['saved_update_ms']:.3f} | {x['saved_ms']:.3f} |"
                    )
            suffix = "最大单卡设备用量（MiB）"
        else:
            suffix = "标记后局部键未变的图块占比（%）"
            lines.extend(
                [
                    "",
                    (
                        "下表只计 177 个更新帧。工作量按四卡累计，阶段耗时按帧取四卡最大值再累加。"
                        "tiles 的筛选与清空包括标记和清空两步，final 在同一核函数中检查并保留原胜者。"
                        "各阶段的最慢卡可能不同，整段耗时以墙钟计。"
                    ),
                    "",
                    "| 条件 | 方法 | 光栅簇数 | 片元数 | 传输（MiB） | 筛选与清空 | 其中标记 | 其中清空 | 光栅化 |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for x in methods:
                seed = f"{x['update_seed_ms']:.3f}" if x["method"] in ("tiles", "final") else "—"
                mark = f"{x['update_mark_ms']:.3f}" if x["method"] == "tiles" else "—"
                clear = f"{x['update_clear_ms']:.3f}" if x["method"] == "tiles" else "—"
                lines.append(
                    f"| {x['block']} | {x['method']} | {x['clusters']:,} | {x['fragments']:,} | "
                    f"{x['update_wire_bytes'] / 2**20:.2f} | {seed} | {mark} | {clear} | "
                    f"{x['update_raster_ms']:.3f} |"
                )
        lines.extend(
            [
                "",
                f"| 条件 | 方法 | 整段 | 起始帧累计 | 更新帧累计 | 连续回放 | {suffix} |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for x in methods:
            value = x["max_device_bytes"] / 2**20 if suite == "S2" else x["unchanged_marked_pct"]
            value = f"{value:.2f}" if value != "NA" else "—"
            lines.append(
                f"| {x['block']} | {x['method']} | {x['total_ms']:.3f} | {x['start_ms']:.3f} | "
                f"{x['update_ms']:.3f} | {x['continuous_ms']:.3f} | {value} |"
            )
        lines.append("")
    return "\n".join(lines)
