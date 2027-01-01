"""Check the principal published comparisons using only Python and the compact tables.

No archive, rendering code, CUDA, or third-party module is read. This complements
verification of the source records and the literal manuscript table blocks.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("total", "wall", "p95", "p99", "peak")


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence check failed: {label}")


def equal(x, y, label):
    require(isclose(float(x), float(y), rel_tol=5e-9, abs_tol=1e-8), (label, x, y))


def load(name, n):
    path = R("results/tables/diagnostics") / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        result = list(csv.DictReader(stream))
    require(len(result) == n, (path, len(result), n))
    return result


def group(rows, *keys):
    g = defaultdict(list)
    for row in rows:
        g[tuple(row[k] for k in keys)].append(row)
    return dict(g)


def index(rows, *keys):
    groups = group(rows, *keys)
    require(len(groups) == len(rows), ("duplicate keys", keys))
    return {k: v[0] for k, v in groups.items()}


def total(rows, field):
    return sum(int(x[field]) for x in rows)


def controls():
    traces = [r for r in load("visibility", 23) if r["input"] in {"regis", "dgm"}]
    require(
        tuple(
            total(traces, k)
            for k in ("frames", "omitted", "wrong_frames", "wrong_key_pixels")
        )
        == (885, 1824, 93, 2238),
        "omission experiment",
    )
    counts = index(load("height_counts", 18), "trace", "start")
    h = counts["z4d180", "False"]
    before, after = int(h["Q_original"]), int(h["Q"])
    require(before - after == int(h["saved"]) == 4554182662, "query difference")
    for x in counts.values():
        require(
            int(x["active"])
            == sum(int(x[k]) for k in ("pruned", "hidden_only", "eligible_intervals")),
            "interval partition",
        )
        require(
            int(x["Q_original"]) - int(x["saved"]) == int(x["Q"]),
            "negative visit count",
        )

    primary = index(load("primary", 5), "model", "trace")
    rounds = group(load("m4_rounds", 180), "model", "trace")
    effects = index(load("contributions", 30), "model", "trace", "round")
    require(primary.keys() == rounds.keys(), "m4 inputs")
    for case, rows in rounds.items():
        by_round = group(rows, "round")
        require(len(by_round) == 6, case)
        ratios = defaultdict(list)
        for (r,), sample in by_round.items():
            t = {x["method"]: float(x["total"]) for x in sample}
            b = {x["method"]: int(x["wire"]) for x in sample}
            require(len(t) == 6, (case, r))
            v, i, d, j = (t[m] for m in ("V", "incV", "fullID", "final"))
            ratios["save_pct"].append(100 * (v - j) / v)
            ratios["byte_pct"].append(100 * (b["V"] - b["final"]) / b["V"])
            ratios["extra_pct"].append(100 * (i - j) / i)
            effect = effects[(*case, r)]
            equal(effect["redraw"], (v - i + d - j) / 2, case)
            equal(effect["protocol"], (v - d + i - j) / 2, case)
            equal(float(effect["redraw"]) + float(effect["protocol"]), v - j, case)
        for metric, changes in ratios.items():
            equal(median(changes), primary[case][metric], (case, metric))
    print(
        "Omission: 93/885 incorrect frames. Height bound: "
        f"{100 * (1 - after / before):.2f}% fewer visits in the 358 edits."
    )
    for k in ("save_pct", "byte_pct", "extra_pct"):
        values = [float(v[k]) for v in primary.values()]
        print(f"m4 {k}: {min(values):.2f} to {max(values):.2f}%.")


def partition():
    with (R("results/tables/diagnostics/E2分区核对.csv")).open(
        newline="", encoding="utf-8-sig"
    ) as file:
        baseline = index(list(csv.DictReader(file)), "model", "trace", "coarse", "fine")
    require(len(baseline) == 34, "17 inputs and 2 nested splits")
    parts = index(load("split_parts", 94), "model", "trace", "coarse", "fine", "part")
    all_frames = []
    edits = []
    for key, c in baseline.items():
        a = parts[(*key, "all")]
        all_frames.append(a)
        extra = int(a["extra_hit"]) + int(a["extra_rejected"])
        require(extra == int(c["added_Q"]), key)
        require(int(c["added_S"]) == int(a["extra_bound"]), key)
        require(
            extra - int(a["extra_bound"])
            == int(a["delta_sortedH"])
            == int(c["delta_QH"]),
            key,
        )
        require(
            int(c["fine_remote_changed"]) - int(c["remote_changed"])
            == int(a["remote_delta"]),
            key,
        )
        require(
            int(a["from_local"]) + int(a["from_remote"]) == int(a["remote_delta"]), key
        )
        require(
            4 * int(a["remote_delta"])
            + 8 * int(a["runs_delta"])
            + 8 * (int(c["fine"]) - int(c["coarse"])) * int(c["frames"])
            == int(a["byte_delta"]),
            key,
        )
        if c["coarse"] == "2" and int(c["frames"]) > int(c["starts"]):
            e = parts[(*key, "edit")]
            require(int(c["edit_newly_remote"]) == int(e["from_local"]), key)
            require(
                int(c["fine_edit_remote"]) - int(c["edit_remote"])
                == int(e["remote_delta"]),
                key,
            )
            edits.append(e)
    require(
        tuple(
            total(all_frames, k)
            for k in ("extra_hit", "extra_rejected", "extra_bound", "delta_sortedH")
        )
        == (3829829, 146692, 16613, 3959908),
        "nested totals",
    )
    require(
        tuple(
            total(edits, k)
            for k in ("frames", "remote_delta", "from_local", "from_remote")
        )
        == (2273, 46456950, 46428739, 28211),
        "remote edit totals",
    )
    roots = [
        v for v in load("root_bounds", 282) if v["cards"] == "4" and v["part"] == "all"
    ]
    inputs = group(roots, "model", "trace")
    require(len(inputs) == 17, "four-GPU inputs")
    for key, rows in inputs.items():
        require(
            {r["root"] for r in rows} == {"0", "1", "2", "3"} and len(rows) == 4, key
        )
        require(len({r["base"] for r in rows}) == 1, key)
        for x in rows:
            require(int(x["bytes_min"]) <= int(x["bytes_max"]), key)
            if x["root"] == "0":
                require(int(x["bytes_min"]) == int(x["bytes_max"]) == 0, key)
    base = sum(int(rows[0]["base"]) for rows in inputs.values())
    low, high = (
        sum(max(int(r[k]) for r in rows) for rows in inputs.values())
        for k in ("bytes_min", "bytes_max")
    )
    common = max(total(rows, "bytes_max") for rows in group(roots, "root").values())
    require(
        (base, low, high, common) == (1980763136, 0, 114014412, 42067280),
        "compositor bounds",
    )
    print(
        f"Nested splits: 3,959,908 extra visits. Logical byte savings at most {100 * high / base:.2f}% per-input choice, {100 * common / base:.2f}% common choice."
    )


def development():
    individual = group(load("E2_408", 408), "model", "trace")
    budgets = index(load("E2_budgets", 272), "model", "trace", "ms", "gb")
    require(len(individual) == 17, "individual inputs")
    medium = individual[("REGIS", "medium")]
    boundaries = {
        cards: min(float(x["worst_frame"]) for x in medium if x["cards"] == cards)
        for cards in ("1", "2", "4")
    }
    require(
        (
            isclose(boundaries["1"], 1.787341, abs_tol=1e-6)
            and isclose(boundaries["2"], 1.032377, abs_tol=1e-6)
            and isclose(boundaries["4"], 0.652521, abs_tol=1e-6)
        ),
        ("medium card boundaries", boundaries),
    )
    expected = {
        ("1", "1"): set(),
        ("1", "2"): set(),
        ("1", "4"): {"V", "final", "finalC"},
        ("2", "1"): {"V", "final", "finalC"},
        ("2", "2"): {"V", "final", "finalC", "top4HC"},
        ("2", "4"): {
            "V",
            "final",
            "finalC",
            "top4HC",
            "list",
            "listH",
            "sorted",
            "sortedH",
        },
    }
    for (limit, cards), names in expected.items():
        actual = {
            x["method"]
            for x in medium
            if x["cards"] == cards and float(x["worst_frame"]) <= float(limit)
        }
        require(actual == names, ("medium feasibility", limit, cards, actual))
    print(
        "Medium 1/2 ms card boundaries and feasible sets agree:",
        {key: round(value, 3) for key, value in boundaries.items()},
    )
    for key, candidates in individual.items():
        require(len(index(candidates, "cards", "method")) == 24, key)
        for t in ("0", "1", "2", "5"):
            for m in ("0", "2", "2.5", "3"):
                record = budgets[(*key, t, m)]
                valid = [
                    x
                    for x in candidates
                    if (t == "0" or float(x["worst_frame"]) <= float(t))
                    and (m == "0" or int(x["process_max"]) <= float(m) * 10**9)
                ]
                require(len(valid) == int(record["feasible"]), (key, t, m))
                if not valid:
                    require(
                        all(
                            record[k] == ""
                            for k in ("cards", "method", "total", "max_ms", "observed")
                        ),
                        (key, t, m),
                    )
                    continue
                winner = min(valid, key=lambda x: float(x["total"]))
                require(
                    (winner["cards"], winner["method"])
                    == (record["cards"], record["method"]),
                    (key, t, m),
                )
                for metric, target in (
                    ("total", "total"),
                    ("worst_frame", "max_ms"),
                    ("process_max", "observed"),
                ):
                    equal(winner[metric], record[target], (key, t, m, target))
    grouped = group(load("E2_264", 264), "case")
    ranks = index(load("E2_best", 220), "case", "metric", "within")
    require(len(grouped) == 11, "11 pooled input groups")
    for (case,), rows in grouped.items():
        require(len(index(rows, "cards", "method")) == 24, case)
        for n in ("0", "1", "2", "4"):
            group_rows = [x for x in rows if n == "0" or x["cards"] == n]
            for metric in METRICS:
                v = min(float(x[metric]) for x in group_rows)
                winners = [
                    (x["cards"], x["method"])
                    for x in group_rows
                    if float(x[metric]) == v
                ]
                r = ranks[case, metric, n]
                equal(r["value"], v, (case, n, metric))
                require(
                    int(r["ties"]) == len(winners)
                    and (r["cards"], r["method"]) in winners,
                    (case, n, metric),
                )
    for v in load("E2_scaling", 176):
        equal(
            float(v["start_mean_saving"]) + float(v["edit_mean_saving"]),
            v["total_mean_saving"],
            v["case"],
        )
    differences = []
    for e in load("endpoint_transfer", 48):
        for side in ("coarse", "fine"):
            pred = 12 * (float(e[f"{side}_B"]) + 14 * float(e[f"{side}_U"]))
            equal(e[f"{side}_est"], pred, e["method"])
        diff = float(e["coarse_est"]) - float(e["fine_est"])
        actual = float(e["coarse_actual"]) - float(e["fine_actual"])
        require(diff * actual > 0, ("direction", e["method"]))
        differences.append(abs(diff - actual))
    require(round(max(differences), 3) == 1.546, "dwell interpolation")
    print(
        "E2: 220 rankings, 272 cap combinations and 48 paired endpoint comparisons agree."
    )


def medians(values, metric, omit=None):
    return {
        k: median(float(x[metric]) for x in vs if x["round"] != omit)
        for (k,), vs in values.items()
    }


def forecast():
    scores = index(load("six_scores", 160), "trace", "metric")
    published = index(load("six_metrics", 5), "metric")
    rounds = group(load("six_rounds", 1152), "trace")
    require(len(rounds) == 32, "held-out conditions")
    for metric in METRICS:
        losses = []
        stable = selected_all = near_all = 0
        for (case,), rows in rounds.items():
            r = scores[case, metric]
            choice = scores[case, "total"]["choice"]
            require(r["choice"] == choice, (case, metric))
            values = group(rows, "method")
            require(
                len(values) == 6
                and all(
                    sorted(int(t["round"]) for t in row) == list(range(1, 7))
                    for row in values.values()
                ),
                case,
            )

            med = medians(values, metric)
            best = min(med.values())
            equal(r["actual"], med[choice], case)
            equal(r["minimum"], best, case)
            require(med[r["oracle"]] == best, case)
            regret = 100 * (med[choice] / best - 1)
            equal(r["regret"], regret, (case, metric))
            losses.append(regret)
            deleted = [medians(values, metric, str(j)) for j in range(1, 7)]
            checks = {
                "stable": all(m[r["oracle"]] == min(m.values()) for m in deleted),
                "selected_all": all(m[choice] == min(m.values()) for m in deleted),
                "within1_all": all(
                    m[choice] <= 1.01 * min(m.values()) for m in deleted
                ),
            }
            for k, value in checks.items():
                require(str(value) == r[k], (case, metric, k))
            stable += checks["stable"]
            selected_all += checks["selected_all"]
            near_all += checks["within1_all"]
        p = published[(metric,)]
        counts = {
            "best": losses.count(0),
            "near": sum(v <= 1 for v in losses),
            "twice": sum(v > 100 for v in losses),
            "mean": mean(losses),
            "worst": max(losses),
            "stable": stable,
            "selected_all": selected_all,
            "within1_all": near_all,
        }
        for k, value in counts.items():
            equal(value, p[k], (metric, k))
        print(
            f"Four-GPU selection, {metric}: {counts['best']}/32 best, {counts['near']}/32 within 1%, mean loss {mean(losses):.3f}%."
        )
    separated = defaultdict(list)
    for v in load("six_ranks", 1152):
        b = int(v["starts"])
        if b < 180:
            gap = float(v["min_start"]) - float(v["max_update"])
            require((gap > 0) == (v["separated"] == "True"), v["trace"])
            separated[v["method"]].append(gap > 0)
            if gap <= 0:
                continue
        for q in (95, 99):
            lo, rem = divmod(179 * q, 100)
            k = int(lo >= 180 - b) + int(lo + (rem > 0) >= 180 - b)
            require(
                v[f"p{q}_sources"] == ("update", "both", "start")[k], (v["trace"], q)
            )
    rates = {k: (sum(a), len(a)) for k, a in separated.items()}
    for k, hits in {
        "list": 168,
        "sorted": 168,
        "sortedH": 168,
        "top4HC": 167,
        "final": 11,
        "finalC": 0,
    }.items():
        require(rates[k] == (hits, 168), ("rounds with disjoint starts and edits", k))
    print(
        "All starts slower than all edits: full lists 504/504, top4HC 167/168, final 11/168, finalC 0/168."
    )


def budget_view(update):
    """Match the self-contained reader to the full-precision E2 observations."""
    source = R("docs/预算对照.html")
    start = '<script type="application/json" id="evidence">'
    html = source.read_text(encoding="utf-8")
    require(html.count(start) == 1, "unique budget data tag")
    prefix, data = html.split(start, 1)
    raw, end, rest = data.partition("</script>")
    require(end and rest, "closed budget data tag")
    entries = [
        [
            r["model"] + "/" + r["trace"],
            int(r["cards"]),
            r["method"],
            float(r["total"]),
            float(r["p95"]),
            float(r["worst_frame"]),
            int(r["process_max"]),
        ]
        for r in load("E2_408", 408)
    ]
    if update:
        raw = json.dumps(entries, separators=(",", ":")).replace("<", r"\u003c")
        source.write_text(prefix + start + raw + end + rest, encoding="utf-8")
    require(json.loads(raw) == entries, "offline reader does not match E2_408")
    print("All 408 inputs to the offline budget view agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-budget",
        action="store_true",
        help="Update only the embedded records in the budget reader after all numeric checks pass",
    )
    args = parser.parse_args()
    controls()
    partition()
    development()
    forecast()
    budget_view(args.write_budget)
