"""Independent, standard-library checks of the portable E1, E3, E5 and memory tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import csv
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from statistics import mean, median

BASE = R("results/tables/validation")
METHODS = ("V", "final", "finalC", "list", "listH", "sorted", "sortedH", "top4HC")
ARMS = tuple(itertools.product(("1", "2", "4"), METHODS))
SIX = tuple((n, k) for n, k in ARMS if n == "4" and k not in ("V", "listH"))
SETS = {
    "fixed1": (("1", "sortedH"),),
    "fixed4": (("4", "final"),),
    "pair4": (("4", "finalC"), ("4", "sortedH")),
    "six4": SIX,
    "eight4": tuple(a for a in ARMS if a[0] == "4"),
    "all": ARMS,
}
MEASURES = ("total", "wall", "peak", "p95", "p99")


def check(value, why):
    if not value:
        raise ValueError(why)


def eq(x, y, why):
    if y is None:
        check(x == "", (why, x))
    elif isinstance(y, (int, float)) and not isinstance(y, bool):
        check(math.isclose(float(x), y, abs_tol=2e-8, rel_tol=1e-10), (why, x, y))
    else:
        check(x == str(y), (why, x, y))


def read(n):
    with (BASE / (n + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def keyed(data, *keys):
    m = {tuple(r[k] for k in keys): r for r in data}
    check(len(m) == len(data), keys)
    return m


def group(data, *keys):
    g = defaultdict(list)
    for r in data:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def arm(row):
    return row["cards"], row["method"]


def early():
    c = read("inventory")
    for field, t in [
        ("paired_replays", 56192),
        ("continuous", 56192),
        ("frames", 10114560),
        ("blocks", 205),
        ("isolated", 7176),
        ("history", 288),
    ]:
        check(sum(int(x[field]) for x in c) == t, field)
    e = read("E1_controls")
    pairs = group(read("E1_paired"), "trace")
    check(len(e) == len(pairs) == 90, "E1 coverage")
    for d in e:
        trace = d["trace"]
        eq(d["QH"], int(d["Q"]) - int(d["S"]), trace)
        eq(
            d["F"],
            sum(int(d[k]) for k in ["S", "hidden_length", "found_length"]),
            trace,
        )
        eq(d["active"], sum(int(d[k]) for k in ["pruned", "hidden", "found"]), trace)
        eq(d["Q_pct"], 100 * int(d["S"]) / int(d["Q"]), trace)
        v = pairs[trace,]
        check(len(v) == 8, trace)
        for k in ["list", "sorted"]:
            gains = []
            for row in v:
                a, b = float(row[k]), float(row[k + "H"])
                eq(row[k + "_H_saved"], a - b, trace)
                eq(
                    row[k + "_H_saved"],
                    float(row[k + "_start_saved"]) + float(row[k + "_edits_saved"]),
                    trace,
                )
                gains.append(100 * (a - b) / a)
            eq(d[k + "_pct"], median(gains), trace)
            check(min(gains) > 0, trace)
    masks = keyed(read("E1_masks"), "az", "alpha", "target_fraction_center", "mask")
    for key, rows in group(e, "az", "alpha", "target_fraction_center").items():
        t = {d["mask"]: d for d in rows}
        check(len({r["S"] for r in rows}) == 1 and len(t) == 3, key)
        for mask in ["low", "high"]:
            gap = int(t[mask]["QH"]) - int(t["none"]["QH"])
            d = masks[(*key, mask)]
            eq(d["extra_QH"], gap, key)
            eq(d["upper_hidden_pct"], 100 * int(t[mask]["hidden_length"]) / gap, key)
    ext = keyed(read("E3_extension"), "trace")
    for k, rows in group(read("E3_configs"), "trace").items():
        costs = {arm(x): float(x["total"]) for x in rows}
        d = ext[k]
        six = min(costs[a] for a in SIX)
        eight = min(costs.values())
        eq(d["time6"], six, k)
        eq(d["time8"], eight, k)
        eq(d["gap_pct"], 100 * (six / eight - 1), k)
        eq(d["six_loss"], 100 * (costs["4", d["choice"]] / six - 1), k)
        eq(d["eight_loss"], 100 * (costs["4", d["choice"]] / eight - 1), k)
    check(
        len(ext) == 32 and sum(r["best8"] == r["choice"] for r in ext.values()) == 18,
        "E3",
    )
    print(
        "Inventory, 90 controlled trajectories and the 32 old-camera extensions agree."
    )


def fits(r, kind, t, gb, target=False):
    if float(gb) and float(r["gpu_GB"]) > float(gb):
        return False
    return not float(t) or float(r[("worst_" if target else "") + kind]) <= float(t)


def forecasts():
    for name, digest in [
        (
            "forecast",
            "796da687141c23e52315df5acd42b7bf03882177adcb0d78aafd520b40ac2427",
        ),
        (
            "predictions",
            "c22d7c8fd8997f8dccaef1d9a7356e5dcde5b30e8864710ec3a8ba8b21fadfe0",
        ),
    ]:
        check(
            hashlib.sha256((BASE / f"locked_{name}.csv").read_bytes()).hexdigest()
            == digest,
            name,
        )
    eps = []
    for k, rows in group(read("locked_same_path"), "zoom", "cards").items():
        spreads = []
        for r in rows:
            x, y = float(r["final"]), float(r["finalC"])
            spreads.append(2 * abs(x - y) / (x + y))
            eq(r["shared_B"], (x + y) / 2, k)
        check(len(spreads) == 24, k)
        eps.append(median(spreads))
    tol = median(eps)
    training = keyed(read("locked_training"), "zoom", "cards", "method")
    candidates = group(read("locked_predictions"), "zoom", "L")
    check(len(training) == 48 and len(candidates) == 12, "training coverage")
    for (z, l), rows in candidates.items():
        check(set(map(arm, rows)) == set(ARMS), z)
        for r in rows:
            params = training[(z, *arm(r))]
            for k in ("B", "U", "peak", "start_max", "gpu_GB"):
                eq(r[k], params[k], k)
            eq(r["epsilon"], tol, z)
            eq(
                r["predicted"],
                180 / int(l) * (float(r["B"]) + (int(l) - 1) * float(r["U"])),
                arm(r),
            )
    choices = keyed(
        read("locked_forecast"),
        "zoom",
        "L",
        "budget",
        "limit_ms",
        "limit_GB",
        "strategy",
        "rule",
    )
    check(len(choices) == 4032, "forecasts")
    for key, r in choices.items():
        z, l, b, t, g, k, rule = key
        opts = [u for u in candidates[z, l] if arm(u) in SETS[k] and fits(u, b, t, g)]
        eq(r["eligible"], len(opts), key)
        if l == "1":
            plain = {u["cards"] for u in opts if u["method"] == "final"}
            opts = [
                u for u in opts if u["method"] != "finalC" or u["cards"] not in plain
            ]
        predicted = None
        best = ("0", "abstain")
        if opts:
            top = min(float(u["predicted"]) for u in opts) * (
                1 + tol if rule == "practical" else 1
            )
            near = [u for u in opts if float(u["predicted"]) <= top]
            pick = min(
                near,
                key=lambda u: (
                    float(u["B"]),
                    int(u["cards"]),
                    METHODS.index(u["method"]),
                ),
            )
            predicted = float(pick["predicted"])
            best = arm(pick)
        eq(r["predicted"], predicted, key)
        check(best == arm(r) == arm(choices[(*key[:-1], "strict")]), key)
    print("Recomputed all 4,032 selections and abstentions from frozen parameters.")
    return choices


def score(choices):
    cfg = {
        k: keyed(r, "cards", "method")
        for k, r in group(read("E5_configs"), "model", "trace").items()
    }
    check(len(cfg) == 72 and all(len(v) == 24 for v in cfg.values()), "full E5")
    primary = keyed(read("E5_primary"), "model", "trace", "metric")
    cases = keyed(
        read("E5_budget_cases"), "model", "trace", "budget", "limit_ms", "limit_GB"
    )
    check(len(cases) == 2016 and len(primary) == 360, "joint cases")
    agg = read("E5_coverage") + [
        r | {"budget": "none", "limit_ms": "0", "limit_GB": "0"}
        for r in read("E5_scores")
    ]
    n = 0
    for summary in agg:
        label = tuple(summary[k] for k in ("budget", "limit_ms", "limit_GB"))
        kind, t, g = label
        k, rule, scope = summary["strategy"], summary["rule"], summary["scope"]
        metric = summary.get("metric", "total")
        main = k == "all" and scope == "all" and rule == "strict"
        counter = Counter()
        chosen, ref = [], []
        for (m, tr), d in cfg.items():
            first = next(iter(d.values()))
            choice = choices[first["zoom"], first["L"], kind, t, g, k, rule]
            u = arm(choice)
            eligible = {
                a: float(s[metric])
                for a, s in d.items()
                if (scope == "all" or a[0] == "4") and fits(s, kind, t, g, True)
            }
            selected = u in d
            valid = u in eligible
            own = set(SETS[k]).intersection(eligible)
            states = {
                "conditions": True,
                "valid": valid,
                "selected": selected,
                "overrun": selected and not valid,
                "no_feasible": not eligible,
                "false_reject": bool(own) and not selected,
            }
            counter.update(states)
            lowest = min(eligible.values()) if eligible else None
            if valid:
                chosen.append(eligible[u])
                ref.append(lowest)
            if main:
                row = (
                    cases[(m, tr, *label)]
                    if metric == "total"
                    else primary[m, tr, metric]
                )
                if not float(t) and not float(g):
                    check(arm(primary[m, tr, metric]) == u, tr)
                for v, flag in states.items():
                    if v != "conditions":
                        eq(row[v], flag, (tr, v, label))
                check(arm(row) == u, tr)
                eq(row["O"], lowest, tr)
                eq(row["S"], float(d[u][metric]) if selected else None, tr)
                eq(
                    row["loss_pct"],
                    100 * (eligible[u] / lowest - 1) if valid else None,
                    tr,
                )
                eq(row["feasible"], len(eligible), tr)
            n += 1
        gaps = [100 * (a / b - 1) for a, b in zip(chosen, ref, strict=True)]
        extra = [a - b for a, b in zip(chosen, ref, strict=True)]
        counter.update({"first": gaps.count(0), "twice": sum(y > 100 for y in gaps)})
        counter.update(
            {"within_" + str(p): sum(y <= p for y in gaps) for p in (0.5, 1, 2, 5)}
        )
        for name, value in counter.items():
            eq(summary[name], int(value), (label, name))
        for field, items, op in [
            ("mean_pct", gaps, mean),
            ("frame_weighted", gaps, mean),
            ("mean_ms", extra, mean),
            ("worst_pct", gaps, max),
            ("worst_ms", extra, max),
        ]:
            eq(summary[field], op(items) if items else None, field)
        eq(
            summary["suite_pct"],
            100 * (sum(chosen) / sum(ref) - 1) if ref else None,
            label,
        )
    check(n == 47520, n)
    print(
        "Recomputed 560 budget summaries and 100 no-cap summaries (20 shared checks)."
    )
    return cfg


def posthoc(cfg):
    info = keyed(read("E5_information"), "group")
    losses = {}
    for k, data in cfg.items():
        minimum = min(float(d["total"]) for d in data.values())
        losses[k] = {j: 100 * (float(data[j]["total"]) / minimum - 1) for j in ARMS}
    for name in ("zoom_L", "camera", "model", "both"):
        grouped = defaultdict(list)
        for (m, tr), cost in losses.items():
            first = next(iter(cfg[m, tr].values()))
            labels = (first["zoom"], first["L"])
            if name in ("model", "both"):
                labels = (*labels, m)
            if name in ("camera", "both"):
                labels = (*labels, tr[3])
            grouped[labels].append(cost)
        hit_max = 0
        hit_minimum = 0
        total = 0
        for items in grouped.values():
            sums = {j: sum(q[j] for q in items) for j in ARMS}
            hits = {j: sum(q[j] == 0 for q in items) for j in ARMS}
            total += min(sums.values())
            hit_max += max(hits.values())
            hit_minimum += hits[min(sums, key=sums.get)]
        row = info[name,]
        eq(row["groups"], len(grouped), name)
        eq(row["max_hits"], hit_max, name)
        eq(row["hits_at_floor"], hit_minimum, name)
        eq(row["mean_floor_pct"], total / 72, name)
    counts = Counter()
    for row in read("E5_matched"):
        suffix = row["zoom"] + "d" + row["L"]

        def get(prefix, d=row, s=suffix):
            return losses[d[prefix + "_model"], "new" + d[prefix + "_camera"] + s]

        a, b = get("first"), get("second")
        eq(row["min_joint_loss"], min((a[j] + b[j]) / 2 for j in ARMS), suffix)
        eq(row["same_best"], min(a, key=a.get) == min(b, key=b.get), suffix)
        counts[row["contrast"]] += 1
    check(counts == {"regions": 48, "windows": 24, "cameras": 36}, counts)
    rows = read("E5_exceed_2ms")
    bad = {(x["model"], x["trace"], *arm(x)) for x in rows}
    events = [v for v in read("E5_events") if (v["model"], v["trace"], *arm(v)) in bad]
    check(
        len(bad) == 7
        and sum(int(v["over_2"]) for v in events) == 251
        and all(v["event"] == "start" or int(v["over_2"]) == 0 for v in events),
        "2ms exceedances",
    )
    for a in (("2", "final"), ("2", "finalC")):
        gap = []
        for d in cfg.values():
            opt = min(
                float(row["total"])
                for row in d.values()
                if float(row["worst_peak"]) <= 2
            )
            check(float(d[a]["worst_peak"]) <= 2, a)
            gap.append(100 * (float(d[a]["total"]) / opt - 1))
        if a[1] == "finalC":
            check(round(mean(gap), 2) == 50.50, a)
    h = group(read("E5_bound"), "L")
    for k, wins in (
        ("sorted", [0, 31, 35, 35, 35, 35]),
        ("list", [0, 27, 33, 33, 35, 34]),
    ):
        for t, n in zip([1, 5, 10, 15, 30, 90], wins, strict=True):
            rows = h[str(t),]
            check(
                len(rows) == 36 and sum(float(e[k + "_ms"]) > 0 for e in rows) == n,
                (k, t),
            )
            for e in rows:
                eq(
                    e[k + "_gap_ms"],
                    float(e[k + "_start_ms"]) + float(e[k + "_edits_ms"]),
                    (k, t),
                )
    print(
        "Joint-choice bounds, 108 paired contrasts, 251 slow starts and dwell groups agree."
    )


def screen_check():
    data = read("E5_memory_shift")
    measured = keyed(read("E5_resources"), "model", "trace", "cards", "method")
    dev = keyed(read("locked_training"), "zoom", "cards", "method")
    rows = keyed(read("E5_memory_screen"), "model", "trace", "limit_GB")
    check(
        len(data) == len(measured) == 1728 and len(rows) == 216, "allocation coverage"
    )
    for (model, trace), grouped in group(data, "model", "trace").items():
        for cap in ("2", "2.5", "3"):
            d = rows[model, trace, cap]
            allowed = []
            shared = []
            kept = 0
            outside = 0
            for r in grouped:
                tr = dev[(r["zoom"], *arm(r))]
                test = measured[(model, trace, *arm(r))]
                estimate = (
                    round(float(tr["gpu_GB"]) * 1e9)
                    - 1675387360
                    + int(test["model_bytes"])
                )
                eq(r["adjusted_bytes"], estimate, trace)
                passes = estimate <= float(cap) * 1e9
                feasible = int(test["process_gpu"]) <= float(cap) * 1e9
                kept += int(passes)
                if feasible:
                    allowed.append(float(r["total"]))
                    if passes:
                        shared.append(float(r["total"]))
                    elif r["method"] not in ("list", "listH", "sorted", "sortedH"):
                        outside += 1
            eq(d["retained"], kept, trace)
            eq(d["retained_feasible"], len(shared), trace)
            eq(d["feasible"], len(allowed), trace)
            eq(d["missed"], len(allowed) - len(shared), trace)
            eq(d["missed_lists"], len(allowed) - len(shared) - outside, trace)
            eq(d["infeasible_retained"], kept - len(shared), trace)
            eq(
                d["gap_pct"],
                100 * (min(shared) / min(allowed) - 1) if shared else None,
                trace,
            )
    limited = [
        r for r in rows.values() if r["limit_GB"] == "2" and r["model"] != "REGIS"
    ]
    check(
        sum(int(v["retained_feasible"]) for v in limited) == 840
        and sum(int(v["missed_lists"]) for v in limited) == 228
        and sum(float(v["gap_pct"]) > 0 for v in limited) == 10,
        "Swiss device usage",
    )
    check(
        sum(
            int(v["infeasible_retained"])
            for v in rows.values()
            if v["limit_GB"] == "2.5"
        )
        == 12,
        "2.5 GB",
    )
    feedback = [r for r in read("checks_feedback") if r["injected"] == "1"]
    check(
        len(feedback) == 2
        and feedback[0]["build_frames"]
        == feedback[1]["build_frames"]
        == "4 128 146 163 189",
        "controls",
    )
    print(
        "Device-size decomposition, three retrospective caps and injected feedback agree."
    )


if __name__ == "__main__":
    early()
    posthoc(score(forecasts()))
    screen_check()
