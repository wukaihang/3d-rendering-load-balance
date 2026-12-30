"""从第三章封存表复算第四章的实验设计尺度。仅依赖 Python 3.10+ 标准库。"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[3] / "results" / "tables" / "validation"
PIXELS = 1920 * 1080
FRAME_COUNT = 180
METHODS = {"V", "final", "finalC", "list", "listH", "sorted", "sortedH", "top4HC"}


def read(path, count):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != count:
        raise ValueError(f"{path.name} 应有 {count} 行，实有 {len(rows)} 行")
    return rows


def indexed(rows):
    result = {}
    for row in rows:
        key = row["model"], row["trace"], int(row["cards"]), row["method"]
        if key in result:
            raise ValueError(f"重复的轨迹配置 {key}")
        result[key] = row
    return result


def finite_positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"预期有限正数，实得 {value}")
    return value


def minimum_frames(build, update, redraw):
    """求最小正整数 n，使 B + (n-1) U <= n V。返回 None 表示不存在。"""
    if build <= redraw:
        return 1
    if redraw <= update:
        return None
    return math.ceil((build - update) / (redraw - update))


def screen(configs, pools):
    traces = sorted({key[:2] for key in configs})
    expected = {(m, t, g, a) for m, t in traces for g in (1, 2, 4) for a in METHODS}
    if set(configs) != expected or len(traces) != 72:
        raise ValueError("配置集合与 E5 设计不符")
    rows = []
    for model, trace in traces:
        one = {a: configs[model, trace, 1, a] for a in METHODS}
        zooms = {(int(row["zoom"]), int(row["L"])) for row in one.values()}
        if len(zooms) != 1:
            raise ValueError(f"同一轨迹下倍率或段长不一致 {trace}")
        zoom, dwell = zooms.pop()
        if dwell == 1:  # 每帧建立新视图，没有更新帧
            continue
        table = one["sortedH"]
        for method in ("sortedH", "V", "finalC"):
            r = one[method]
            starts = FRAME_COUNT // dwell
            for field, avg, count in (("start_sum", "B", starts), ("other_sum", "U", FRAME_COUNT - starts)):
                if not math.isclose(float(r[field]), finite_positive(r[avg]) * count, abs_tol=1e-7):
                    raise ValueError(f"事件数与均值不符 {trace} {method} {field}")
        build, update = float(table["B"]), float(table["U"])
        redraw = float(one["V"]["U"])
        slots = int(pools[model, trace, 1, "sortedH"]["largest_pool"])
        # 仅估算有序片元、偏移和每像素下界。剔除构造暂存、容量冗余和设备上下文。
        payload = 16 * slots + 4 * (PIXELS + 1) + 4 * PIXELS
        if not (slots > 0 and update < redraw < build):
            raise ValueError(f"需重新判定成本顺序或载荷 {model} {trace}")
        crossover = minimum_frames(build, update, redraw)
        light_build = float(one["finalC"]["B"])
        light_update = float(one["finalC"]["U"])
        if not (light_build < build and update < light_update):
            raise ValueError(f"需重新判定轻状态路径的交点 {trace}")
        versus_light = 1 + math.ceil((build - light_build) / (light_update - update))
        for n in (versus_light - 1, versus_light):
            faster = build + (n - 1) * update <= light_build + (n - 1) * light_update
            if faster != (n == versus_light):
                raise ValueError(f"轻状态临界点校验失败 {trace}")
        if not (build + (crossover - 1) * update <= crossover * redraw and
                build + (crossover - 2) * update > (crossover - 1) * redraw):
            raise ValueError(f"临界点校验失败 {trace}")
        rows.append(dict(
            model=model, trace=trace, zoom=zoom, L=dwell, B_ms=build, U_ms=update,
            V_ms=redraw, V_start_ms=float(one["V"]["B"]),
            finalC_start_ms=light_build, finalC_edit_ms=light_update,
            wait_vs_redraw_ms=redraw - update, wait_vs_rebuild_ms=build - update,
            crossover_frames=crossover,
            crossover_vs_finalC_frames=versus_light,
            delayed_move_break_even_frames=2 * crossover - 1,
            crossover_if_redraw_plus_100us=minimum_frames(build, update, redraw + 0.1),
            crossover_if_redraw_plus_250us=minimum_frames(build, update, redraw + 0.25),
            peak_fragments=slots, peak_table_bytes=payload,
            copy_break_even_GBps=payload / 1e6 / (build - update),
            sortedH_total_ms=float(table["total"]), finalC_total_ms=float(one["finalC"]["total"]),
            V_total_ms=float(one["V"]["total"]), process_peak_GB=float(table["gpu_GB"]),
        ))
    groups = Counter((r["model"], r["zoom"], r["L"]) for r in rows)
    if groups != Counter({(m, z, d): 2 for m in ("G1", "G2", "REGIS")
                          for z in (1, 4) for d in (5, 10, 15, 30, 90)}):
        raise ValueError("区域、倍率与段长交叉不完整")
    return rows


def summary(rows):
    def describe(group, key):
        data = [r[key] for r in group]
        return dict(low=min(data), median=median(data), high=max(data))
    fields = ("B_ms", "U_ms", "V_ms", "wait_vs_redraw_ms", "wait_vs_rebuild_ms",
              "crossover_frames", "crossover_vs_finalC_frames", "delayed_move_break_even_frames",
              "crossover_if_redraw_plus_100us", "crossover_if_redraw_plus_250us",
              "peak_table_bytes", "copy_break_even_GBps", "process_peak_GB")
    result = {k: describe(rows, k) for k in fields}
    result["n"] = len(rows)
    result["V_no_slower_than_finalC_edits"] = sum(r["V_ms"] <= r["finalC_edit_ms"] for r in rows)
    result["copy_faster_count_if_no_overhead"] = {
        str(b): sum(r["copy_break_even_GBps"] < b for r in rows) for b in (12, 16, 24, 32, 48, 64, 96)
    }
    by_length = defaultdict(list)
    by_model = defaultdict(list)
    for r in rows:
        by_length[r["L"]].append(r)
        by_model[f"{r['model']}_{r['zoom']}x"].append(r)
    result["by_dwell"] = {
        d: dict(n=len(group),
                sortedH_beats_finalC=sum(r["sortedH_total_ms"] < r["finalC_total_ms"] for r in group),
                sortedH_beats_V=sum(r["sortedH_total_ms"] < r["V_total_ms"] for r in group),
                mean_frame_ms_median=median(r["sortedH_total_ms"] / FRAME_COUNT for r in group))
        for d, group in sorted(by_length.items())
    }
    result["by_model_zoom"] = {
        m: {k: describe(group, k) for k in fields} for m, group in sorted(by_model.items())
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    paths = {name: args.tables / (name + ".csv") for name in
             ("E5_configs", "E5_max_pool", "E5_exceed_2ms", "locked_training")}
    configs = indexed(read(paths["E5_configs"], 1728))
    pools = indexed(read(paths["E5_max_pool"], 864))
    exceed = read(paths["E5_exceed_2ms"], 7)
    rows = screen(configs, pools)
    report = summary(rows)
    report["historical_selected_cases"] = {
        k: sum(int(r[k]) for r in exceed) for k in ("over_frames", "over_starts")
    }
    # 仅供构造压力样例。轨迹计时表不进入调度器的在线输入。
    train = read(paths["locked_training"], 48)
    calibration = {}
    for z in (1, 4):
        base = {r["method"]: r for r in train if int(r["cards"]) == 1 and int(r["zoom"]) == z}
        if set(base) != METHODS:
            raise ValueError("缺少开发端标定项")
        calibration[z] = dict(B=finite_positive(base["sortedH"]["B"]),
                              U=finite_positive(base["sortedH"]["U"]),
                              V=finite_positive(base["V"]["U"]),
                              light_B=finite_positive(base["finalC"]["B"]),
                              light_U=finite_positive(base["finalC"]["U"]))
    report["development_ms"] = calibration
    report["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "conditions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"复算 {len(rows)} 条单卡轨迹，覆盖 {len(report['by_model_zoom'])} 个区域与倍率组合")
    for k in ("wait_vs_redraw_ms", "wait_vs_rebuild_ms", "crossover_frames", "copy_break_even_GBps"):
        print(k, report[k])


if __name__ == "__main__":
    main()
