"""Independent finite checks and raw-data reduction for the four-card experiment."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import combinations, combinations_with_replacement, product
from math import inf
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def require(ok, label):
    if not ok:
        raise ValueError(f"Check failed: {label}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(folder):
    recorded = {}
    for line in (folder / "run.txt").read_text().splitlines():
        bits = line.split(maxsplit=1)
        if len(bits) == 2 and len(bits[0]) == 64 and set(bits[0]) <= set("0123456789abcdef"):
            recorded[bits[1].strip()] = bits[0]
    for name in ("run_ranges.py", "history_trace.cu", "range_cache.cu", "resident.cu",
                 "range_core.cuh"):
        require(recorded.get(name) == digest(HERE / name), f"source version: {name}")
    trace = ROOT / "ch3/results/validation/design/E5_REGIS.trace.csv"
    require(recorded.get(trace.name) == digest(trace), "trace version")
    with (ROOT / "ch4/code/model-library/models.csv").open() as f:
        catalogue = {row["model"]: row["sha256"] for row in csv.DictReader(f)}
    for model in ("REGIS", "G_08_01"):
        require(recorded.get(model) == catalogue[model], f"model version: {model}")


def lifetimes(pixel):
    """Slow definition using all preceding layers. Keys are list positions."""
    seen = {}
    for key, (h, layer) in enumerate(pixel):
        heights = sorted(seen.values())
        fourth = heights[3] if len(heights) >= 4 else inf
        stop = min(seen.get(layer, inf), fourth)
        if h < stop:
            yield key, h, stop
        seen[layer] = min(seen.get(layer, inf), h)


def finite():
    # Five layers, including a repeated one. Exercise both orders of the
    # repeated pair, three equal-height groups, and nonmonotone key orders.
    masks = [set(s) for k in range(4) for s in combinations(range(5), k)]
    points = (-2, -1, 0, 1, 2)
    checks = Counter()
    for layers in ((0, 0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 0), (0, 1, 2, 0, 3, 4)):
        for hs in product((-1, 0, 1), repeat=len(layers)):
            pixel = tuple(zip(hs, layers))
            intervals = list(lifetimes(pixel))
            truth = []
            for d in points:
                winners = set()
                for hidden in masks:
                    w = next((i for i, (h, g) in enumerate(pixel) if h <= d and g not in hidden), None)
                    if w is not None:
                        winners.add(w)
                    checks["pixel_queries"] += 1
                # Independent categorical top-4 reduction at a single threshold.
                best = {}
                for i, (h, layer) in enumerate(pixel):
                    if h <= d:
                        best.setdefault(layer, i)
                require(winners == set(list(best.values())[:4]), "distinct first four")
                require(winners == {k for k, a, b in intervals if a <= d < b}, "winning interval")
                truth.append(winners)
            for l, r in combinations(range(len(points) + 1), 2):
                left = points[l]
                right = points[r] if r < len(points) else inf
                expected = set().union(*truth[l:r])
                predicted = {k for k, a, b in intervals if a < right and b > left}
                require(expected == predicted, "minimum record set")
                checks["intervals"] += 1
    print("Finite checks:", dict(checks))


def cover_checks():
    # Test all multisets of three lifetimes on four bins. Four cards can
    # choose any continuous ranges, including identical or empty assignments.
    k = 4
    spans = list(combinations(range(k + 1), 2))
    choices = []
    for assignment in combinations_with_replacement([(0, 0), *spans], 4):
        counts = tuple(sum(l <= j < r for l, r in assignment) for j in range(k))
        if min(counts) >= 2:
            choices.append((assignment, counts))
    checks = Counter()
    for data in combinations_with_replacement(spans, 3):
        cost = {(l, r): 1 + sum(a < r and b > l for a, b in data) for l, r in spans}
        cost[0, 0] = 0
        direct = [(max(cost[region] for region in alloc), counts) for alloc, counts in choices]
        peak = min(max(cost[0, j], cost[j, k]) for j in range(1, k))
        require(min(p for p, _ in direct) == peak, "minimum card budget")
        checks["inputs"] += 1
        for budget in range(peak, cost[0, k] + 1):
            end = max(j for j in range(1, k+1) if cost[0, j] <= budget)
            start = min(j for j in range(k) if cost[j, k] <= budget)
            require(start <= end, "gap in cover")
            for j in range(k):
                possible = max(c[j] for p, c in direct if p <= budget)
                require(possible == 2 + 2 * (start <= j < end), "pointwise maximum")
                checks["bin_budgets"] += 1
    print("Four-card covers:", dict(checks), "feasible assignments per input:", len(choices))


def matched_histograms():
    first = ("AAAB", "BCBA")
    second = ("AABA", "BCAB")

    def signatures(pixels):
        return [sorted(p) for p in pixels], [sorted(t) for t in zip(*pixels)]

    def costs(pixels):
        intervals = [(low, high) for p in pixels
                     for _, low, high in lifetimes(list(enumerate(p))[::-1])]
        return [(sum(low < cut for low, _ in intervals), sum(high > cut for _, high in intervals))
                for cut in range(1, 4)]
    require(signatures(first) == signatures(second), "matched input histograms")
    require(costs(first) == [(2, 7), (4, 5), (6, 5)], "first split")
    require(costs(second) == [(2, 7), (4, 7), (6, 5)], "second split")


def grouped(path, keys):
    groups = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            groups[tuple(row[k] for k in keys)].append(row)
    return groups


def history(folder):
    rows = grouped(folder / "history.csv.gz", ("model", "view", "dwell", "frame"))
    expected = product(("REGIS", "G_08_01"), ("P1", "P4", "Q1", "Q4"),
                       ("1", "5", "10", "15", "30", "90"), map(str, range(180)))
    require(set(rows) == set(expected), "trace coverage")
    totals = defaultdict(Counter)
    for (model, view, dwell, frame), observations in rows.items():
        rules = {"first", "change", "rolling", "previous_mask", "distinct"}
        require(len(observations) == 5 and {r["rule"] for r in observations} == rules, "rules")
        require(len({r["active"] for r in observations}) == 1, "common foreground")
        for r in observations:
            age = int(r["age"])
            require(age == int(frame) % int(dwell), "view reset")
            for key in ("first", "second"):
                anchor = int(r[key])
                require(anchor == -1 or int(frame)-age <= anchor < int(frame), "history time")
            c = Counter({k: int(r[k]) for k in ("active", "exact_one", "from_a", "from_b",
                                                "single", "pair", "extra")})
            require(c["exact_one"] <= c["single"] <= c["pair"] <= c["active"], "reuse subset")
            require(max(c["from_a"], c["from_b"]) <= c["single"] <= c["from_a"] + c["from_b"],
                    "single sources")
            require(c["extra"] == c["pair"] - c["single"] and (age or not c["pair"]), "extra hits")
            totals[model, r["rule"]].update(c)
    print("model,rule,active,exact_one,from_a,from_b,single,pair,extra")
    for (model, rule), c in sorted(totals.items()):
        print(model, rule, *c.values(), sep=",")


def storage(n):
    return 8 * 1920 * 1080 + 4 + 16 * n


def summarize(folder):
    history(folder)
    key = ("model", "view", "begin")
    hist = grouped(folder / "events.csv", key)
    cards = grouped(folder / "cards.csv", key)
    audits = grouped(folder / "audit.csv", key)
    expected = set(product(("REGIS", "G_08_01"), ("P1", "P4", "Q1", "Q4"), ("0", "90")))
    require(hist.keys() == cards.keys() == audits.keys() == expected, "experiments")
    print("model,view,begin,cut,raw_bytes,all_bytes,half_bytes,band_bytes,optimal_bytes,"
          "start_ms,profile_ms,pack_all_ms,full90_ms,all90_ms,pack_split_sum_ms,split90_ms")
    for scene, data in sorted(hist.items()):
        require([int(r["edge"]) for r in data] == list(range(65)), "edges")
        raw = int(data[0]["raw"])
        a, b, u, v = [[int(r[f]) for r in data] for f in ("born", "gone", "before", "distinct")]
        for values in (a, b, u, v):
            require(values == sorted(values) and not values[0], "prefix counts")
        require(a[64] == b[64] <= u[64] == raw, "profile totals")

        def cost(i, j):
            return a[j] - b[i]

        def band(i, j):
            return u[j] - u[i] + v[i]

        for l, r in combinations(range(65), 2):
            require(0 <= cost(l, r) <= band(l, r) <= raw, "baseline inclusion")

        def peak(j):
            return max(cost(0, j), cost(j, 64))

        cut = min(range(1, 64), key=peak)
        simple = min(max(band(0, j), band(j, 64)) for j in range(1, 64))
        require(len(cards[scene]) == 4 and {int(r["rank"]) for r in cards[scene]} == set(range(4)),
                "worker ranks")
        for row in cards[scene]:
            l, r = (0, cut) if int(row["rank"]) < 2 else (cut, 64)
            require([int(row[k]) for k in ("left", "right", "cut", "raw", "kept", "bytes", "errors")] ==
                    [l, r, cut, raw, cost(l, r), storage(cost(l, r)), 0], "worker table")
        for metric, n in (("frames", 90), ("edges", 189)):
            values = [int(x[metric]) for x in sorted(cards[scene], key=lambda x: int(x["rank"]))]
            require(values[0::2] == values[1::2] and sum(values) == 2 * n, "double coverage")

        rows = audits[scene]
        require(len(rows) == 15, "timed rounds")
        samples = []
        for rep in range(5):
            arm = {x["range"]: x for x in rows if int(x["round"]) == rep}
            require(int(arm["all"]["frames"]) == 90 and
                    int(arm["left"]["frames"]) + int(arm["right"]["frames"]) == 90, "query totals")
            for name, l, r in (("all", 0, 64), ("left", 0, cut), ("right", cut, 64)):
                require([int(arm[name][k]) for k in ("left", "right", "kept", "raw")] ==
                        [l, r, cost(l, r), raw], "measured table")
            pair = [sum(float(arm[k][field]) for k in ("left", "right"))
                    for field in ("build_ms", "range_query_ms")]
            samples.append([float(arm["all"][k]) for k in
                            ("start_ms", "profile_ms", "build_ms", "full_query_ms", "range_query_ms")] + pair)
        print(*scene, cut, *map(storage, (raw, a[64], peak(32), simple, peak(cut))),
              *(f"{median(s):.6f}" for s in zip(*samples)), sep=",")



def replay(folder):
    layout = ("pair", "split", "restricted", "expanded", "full")
    key = ("model", "view", "layout", "round")
    batches = grouped(folder / "resident.csv.gz", key)
    memory = grouped(folder / "memory.csv", key)
    hist = grouped(folder / "events.csv", ("model", "view", "begin"))
    expected = set(product(("REGIS", "G_08_01"), ("P4", "Q4"), layout, map(str, range(5))))
    require(memory.keys() == batches.keys() == expected, "replay conditions")
    samples = defaultdict(list)
    for condition in sorted(expected):
        model, view, kind, rep = condition
        data = hist[model, view, "0"]
        a, b = [list(map(int, (x[k] for x in data))) for k in ("born", "gone")]
        size = lambda l, r: storage(a[r] - b[l])
        peak = lambda j: max(size(0, j), size(j, 64))
        j = min(range(1, 64), key=peak)
        cap = (115 * peak(j) + 99) // 100
        lo = min(l for l in range(64) if size(l, 64) <= cap)
        hi = max(r for r in range(1, 65) if size(0, r) <= cap)
        require(lo <= j <= hi and len(memory[condition]) == 1, "overlap")
        row = memory[condition][0]
        require([int(row[k]) for k in ("cut", "lo", "hi", "cap")] == [j, lo, hi, cap], "coverage")
        total = {"pair": 12 * size(0, 64), "full": 24 * size(0, 64),
                 "split": 12 * (size(0, j) + size(j, 64))}.get(kind, 12 * (size(0, hi) + size(lo, 64)))
        require(all(int(row["bytes" + str(rank)]) == total for rank in range(4)), "private bytes")
        require(len(batches[condition]) == 120, "ticks per run")
        for staggered in ("0", "1"):
            obs = [r for r in batches[condition] if r["staggered"] == staggered]
            require([int(r["tick"]) for r in obs] == list(range(60)), "missing tick")
            delays = []
            late = four = worst = 0
            for r in obs:
                queues = [int(r["n" + str(g)]) for g in range(4)]
                require(sum(queues) == 24, "work conservation")
                worst = max(worst, max(queues))
                delays.append(float(r["last_ms"]))
                require(0 < float(r["service_ms"]) <= float(r["sum_ms"]) + 1e-5 and
                        float(r["sum_ms"]) <= 24 * delays[-1] + 1e-4, "response times")
                late += int(r["late"])
                four += int(r["choices4"])
            if kind not in ("full", "expanded"):
                require(four == 0, "restricted route")
            if kind == "full":
                require(four == 1440, "full route")
            samples[model, view, kind, staggered].append(
                (total, four, worst, sum(delays) / 60, sorted(delays)[56], late))
    print("model,view,layout,staggered,bytes_per_gpu,choices4,queue_max,last_mean_ms,last_p95_ms,late_total")
    for group, records in sorted(samples.items()):
        const, four, worst, avg, tail, late = zip(*records)
        require(len(records) == 5 and len(set(const)) == len(set(four)) == 1, "identical workload")
        print(*group, const[0], four[0], max(worst), f"{median(avg):.6f}", f"{median(tail):.6f}",
              sum(late), sep=",")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path)
    args = cli.parse_args()
    finite()
    matched_histograms()
    cover_checks()
    if args.folder:
        manifest(args.folder)
        summarize(args.folder)
        replay(args.folder)
