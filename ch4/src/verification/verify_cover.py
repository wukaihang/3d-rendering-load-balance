"""Cross-check four-card table budgets with a general integer multicover."""

import argparse
import csv
import math
import platform
from itertools import combinations, product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from verify_ranges import HERE, digest, grouped, require, storage

DATA = HERE.parents[1] / "results" / "verification"
EVENTS = DATA / "events.csv"
SCENE = ("model", "view", "begin")
GRID = 64
INTERVALS = list(combinations(range(GRID + 1), 2))


def budgets(rows):
    require([int(r["edge"]) for r in rows] == list(range(GRID + 1)), "edge list")
    a, d, raw, before = (
        [int(r[name]) for r in rows] for name in ("born", "gone", "before", "distinct")
    )
    exact = {(i, j): storage(a[j] - d[i]) for i, j in INTERVALS}
    simple = {(i, j): storage(raw[j] - raw[i] + before[i]) for i, j in INTERVALS}
    return {"exact": exact, "simple": simple}


def scan(cost):
    return min(max(cost[0, j], cost[j, GRID]) for j in range(1, GRID))


def solve(cost):
    """Integer count per interval, with no restriction to prefix/suffix pairs."""
    import highspy as hi
    import numpy as np

    start = perf_counter_ns()
    model = hi.Highs()

    def ok(result):
        require(result == hi.HighsStatus.kOk, "solver API")

    ok(model.setOptionValue("output_flag", False))
    ok(model.setOptionValue("threads", 1))
    n = len(INTERVALS)
    cols = np.arange(n, dtype=np.int32)
    lower = np.zeros(n)
    upper = np.full(n, 4.0)
    ok(model.addVars(n, lower, upper))
    integer = np.full(n, int(hi.HighsVarType.kInteger), dtype=np.uint8)
    ok(model.changeColsIntegrality(n, cols, integer))
    ok(model.addRow(0, 4, n, cols, np.ones(n)))
    for point in range(GRID):
        indices = [i for i, (l, r) in enumerate(INTERVALS) if l <= point < r]
        ok(model.addRow(2, 4, len(indices), indices, np.ones(len(indices))))

    # Search all distinct byte costs. An infeasible test eliminates that budget
    # and all lower ones. The CPU check independently recomputes equation 4.3.
    prices = np.array([cost[interval] for interval in INTERVALS])
    levels = np.unique(prices)
    lo, high = -1, len(levels)
    solution = None
    tests = 0
    while lo + 1 < high:
        mid = (lo + high) // 2
        ok(
            model.changeColsBounds(
                n, cols, lower, np.where(prices <= levels[mid], 4.0, 0.0)
            )
        )
        ok(model.run())
        tests += 1
        status = model.getModelStatus()
        if status == hi.HighsModelStatus.kInfeasible:
            lo = mid
        else:
            require(status == hi.HighsModelStatus.kOptimal, status)
            high = mid
            solution = model.getSolution().col_value
    elapsed = (perf_counter_ns() - start) / 1e6
    require(solution is not None, "no feasible cover")
    allocation = []
    for interval, count in zip(INTERVALS, solution, strict=True):
        require(
            abs(count - round(count)) < 1e-6 and 0 <= round(count) <= 4,
            "non-integral solution",
        )
        allocation.extend([interval] * round(count))
    return levels[high], allocation, tests, elapsed, model.version()


def measure(target):
    rows = []
    checksum = digest(EVENTS)
    for scene, data in sorted(grouped(EVENTS, SCENE).items()):
        for method, cost in budgets(data).items():
            value, allocation, tests, elapsed, version = solve(cost)
            start = perf_counter_ns()
            for _ in range(200):
                best = scan(cost)
            scan_us = (perf_counter_ns() - start) / 200_000
            require(best == value, (scene, method, best, value))
            intervals = allocation + [(0, 0)] * (4 - len(allocation))
            rows.append(
                [
                    *scene,
                    method,
                    cost[0, GRID],
                    value,
                    *(f"{a}-{b}" for a, b in intervals),
                    tests,
                    f"{elapsed:.6f}",
                    f"{scan_us:.6f}",
                    version,
                    platform.python_version(),
                    checksum,
                ]
            )
    with target.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                *SCENE,
                "method",
                "full_bytes",
                "peak_bytes",
                "gpu0",
                "gpu1",
                "gpu2",
                "gpu3",
                "tests",
                "solver_ms",
                "scan_us",
                "highs",
                "python",
                "events_sha256",
            ]
        )
        writer.writerows(rows)


def verify(target):
    measured = grouped(target, SCENE)
    events = grouped(EVENTS, SCENE)
    require(events.keys() == measured.keys() and len(events) == 16, "scene coverage")
    checksum = digest(EVENTS)
    gaps, times, scans = [], [], []
    for key, data in sorted(events.items()):
        costs = budgets(data)
        require([r["method"] for r in measured[key]] == list(costs), (key, "methods"))
        for row in measured[key]:
            cost = costs[row["method"]]
            assigned = [tuple(map(int, row[f"gpu{g}"].split("-"))) for g in range(4)]
            require(all(i == (0, 0) or i in cost for i in assigned), "invalid interval")
            for j in range(GRID):
                require(
                    sum(l <= j < r for l, r in assigned) >= 2, "missing second cover"
                )
            peak = max(cost[i] for i in assigned if i != (0, 0))
            require(peak == int(row["peak_bytes"]) == scan(cost), (key, "optimum"))
            require(int(row["full_bytes"]) == cost[0, GRID], "full range")
            require(
                row["events_sha256"] == checksum and int(row["tests"]) > 0, "source"
            )
            times.append(float(row["solver_ms"]))
            scans.append(float(row["scan_us"]))
        exact, simple = measured[key]
        limit = min(int(exact["full_bytes"]), int(simple["peak_bytes"]))
        peak = int(exact["peak_bytes"])
        gaps.append(limit - peak)
        print(*key, "minimum", peak, "joint budget window", gaps[-1], "bytes")
    print(
        "Solver runs",
        len(times),
        "median ms",
        round(median(times), 4),
        "scan median us",
        round(median(scans), 4),
    )
    print("Positive windows", sum(g > 0 for g in gaps), "range", min(gaps), max(gaps))


def check_layers(k):
    """Compare a bounded prefix scan to all legal masks, including tied heights."""
    layers = tuple(range(k + 2))
    masks = [set(s) for j in range(k + 1) for s in combinations(layers, j)]
    queries = 0
    for where in (1, len(layers)):
        groups = layers[:where] + (0,) + layers[where:]
        for heights in product((-1, 0, 1), repeat=len(groups)):
            active = {}
            stops = []
            for group, height in zip(groups, heights):
                limit = max(active.values()) if len(active) > k else math.inf
                stops.append(min(active.get(group, math.inf), limit))
                active[group] = min(height, active.get(group, math.inf))
                if len(active) > k + 1:
                    del active[max(active, key=active.get)]
            for d in (-2, -1, 0, 1, 2):
                allowed = [i for i, h in enumerate(heights) if h <= d]
                truth = set()
                for mask in masks:
                    for i in allowed:
                        if groups[i] not in mask:
                            truth.add(i)
                            break
                expected = {i for i in allowed if stops[i] > d}
                require(expected == truth, (k, heights, groups, d))
                queries += len(masks)
    print("k", k, "mask queries", queries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--solve", action="store_true", help="create new integer-program records"
    )
    cli.add_argument("file", type=Path, nargs="?", default=DATA / "cover.csv")
    args = cli.parse_args()
    if args.solve:
        measure(args.file)
    verify(args.file)
    for k in (4, 5):
        check_layers(k)
