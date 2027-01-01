"""Check cut sensitivity and replay the unchanged placement heuristics on other views."""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path
from statistics import median

CH4 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CH4 / "src/verification"))

import joint_placement as j
from verify_cover import EVENTS, GRID, SCENE, budgets
from verify_ranges import digest, grouped, require

OUT = CH4 / "results/supplement/placement"
HOLDOUT = (("REGIS", "90"), ("G_08_01", "0"), ("G_08_01", "90"))
QUOTAS = (500, 750, 1000, 1250)
LEVELS = (4, 8, 16, 32, 64)


def grid_rows(data):
    for (model, view, start), rows in sorted(data.items()):
        cost = budgets(rows)["exact"]
        born = [int(r["born"]) for r in rows]
        peaks = {k: max(cost[0, k], cost[k, GRID]) for k in range(1, GRID)}
        for level in LEVELS:
            cuts = range(GRID // level, GRID, GRID // level)
            best = min(cuts, key=peaks.get)
            half = min(cuts, key=lambda k: abs(2 * born[k] - born[-1]))
            yield {
                "model": model,
                "view": view,
                "begin": start,
                "levels": level,
                "cut64": best,
                "peak_bytes": peaks[best],
                "optima": sum(peaks[k] == peaks[best] for k in cuts),
                "width_bytes": peaks[GRID // 2],
                "half_cut64": half,
                "half_bytes": peaks[half],
                "reference_bytes": min(peaks.values()),
            }


def catalogue(data, model, start):
    # The original catalogue is fixed to REGIS, frame 0, and source-hashed.
    options = {layout: [] for layout in j.LAYOUTS}
    for view in j.VIEWS:
        cost = budgets(data[model, view, start])["exact"]
        cuts = range(1, GRID)
        best = min(cuts, key=lambda k: max(cost[0, k], cost[k, GRID]))
        for layout, allowed in (("pair", [GRID]), ("split", [best]), ("joint", cuts)):
            choices = []
            for k, mask in product(allowed, (3, 5, 6, 9, 10, 12)):
                right = cost[k, GRID] if k < GRID else 0
                sizes = tuple(cost[0, k] if mask & (1 << g) else right for g in j.GPUS)
                choices.append(j.Choice(k, mask, sizes))
            options[layout].append(choices)
    return options


def cases(data):
    require(catalogue(data, "REGIS", "0") == j.catalogue(), "original catalogue")
    for model, start in HOLDOUT:
        choices = catalogue(data, model, start)
        for offset, quota, layout in product(range(4), QUOTAS, j.LAYOUTS):
            seq = choices[layout]
            options = seq[offset:] + seq[:offset]
            caps = (quota * j.MB,) * 4
            require(j.lower_bounds(options)[-1] > sum(caps), "search cap too low")
            tag = {"model": model, "begin": start, "first_view": j.VIEWS[offset]}
            yield tag, quota, caps, sum(caps), layout, options


def exclude_next(options, n, layout, caps):
    """Prove infeasibility in integer bytes, without trusting the solver status."""
    bound = j.byte_bound(options, n, caps)
    if bound is None or bound > sum(caps):
        return "byte_bound"
    require(len(set(caps)) == 1, "card symmetry")
    if layout == "pair":
        # A given card can hold at most one copy per user. Even if the other
        # three cards were full, this card would have to hold at least floor.
        floor = bound - sum(caps[1:])
        sizes = [max(choices[0].sizes) for choices in options]
        counts = [range(len(range(v, n, 4)) + 1) for v in range(4)]
        for copies in product(*counts):
            used = sum(c * size for c, size in zip(copies, sizes, strict=True))
            require(not floor <= used <= caps[0], "single-card bound inconclusive")
        return "single_card"

    # All six card pairs are legal for each cut, so sorting the four loads
    # only removes equivalent permutations. Reserve the minimum of each
    # pending user's four entries on every card before extending a state.
    choices = [{p.sizes for p in group} for group in options]
    minimum = [min(map(min, group)) for group in choices]
    peak = [min(map(max, group)) for group in choices]
    limit = caps[0] - sum(minimum[u % 4] for u in range(n))
    states = {(0, 0, 0, 0)}
    for v in sorted((u % 4 for u in range(n)), key=lambda v: -peak[v]):
        limit += minimum[v]
        following = set()
        for a, b, c, d in choices[v]:
            for w, x, y, z in states:
                if (
                    w + a <= limit
                    and x + b <= limit
                    and y + c <= limit
                    and z + d <= limit
                ):
                    following.add(tuple(sorted((w + a, x + b, y + c, z + d))))
        states = following
    require(not states, "found a feasible longer prefix")
    return "enumeration"


def pack(data, saved=None):
    if saved is None:
        import highspy

        version = highspy.Highs().version()
    sha = digest(EVENTS)
    for tag, quota, caps, total, layout, options in cases(data):
        counts = []
        for method, solve in j.METHODS.items():
            certificate = ""
            if saved is None or method != "optimal":
                plan = j.largest(options, caps, total, solve)
            else:
                record = next(saved)
                version = record["highs"]
                lookup = [
                    {f"{p.cut}/{p.mask}": p for p in choices} for choices in options
                ]
                plan = [
                    lookup[u % 4][token]
                    for u, token in enumerate(record["plan"].split())
                ]
            row = j.record(quota, caps, total, layout, method, options, plan)
            if method == "optimal":
                require(len(plan) >= max(counts), "solver below heuristic")
                certificate = exclude_next(options, len(plan) + 1, layout, caps)
                require(
                    j.byte_bound(options, len(plan), caps) == row["total_bytes"],
                    "minimum bytes not attained",
                )
            counts.append(len(plan))
            yield dict(
                **tag,
                **row,
                highs=version if method == "optimal" else "",
                events_sha256=sha,
                excluded_next=certificate,
            )


def write(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(path, expected):
    with path.open() as stream:
        for i, (row, want) in enumerate(
            zip(csv.DictReader(stream), expected, strict=True)
        ):
            require(row == {k: str(v) for k, v in want.items()}, (path, i))


def main(out, solve):
    data = grouped(EVENTS, SCENE)
    require(len(data) == 16, "coverage")
    grid = list(grid_rows(data))
    path = out / "prefixes.csv"
    if solve:
        results = list(pack(data))
        out.mkdir(parents=True, exist_ok=True)
        write(out / "cuts.csv", grid)
        write(path, results)
    verify(out / "cuts.csv", grid)
    with path.open() as stream:
        saved = [r for r in csv.DictReader(stream) if r["method"] == "optimal"]
    require(len(saved) == 144 and all(r["highs"] == "1.11.0" for r in saved), "plans")
    results = list(pack(data, iter(saved)))
    verify(path, results)
    for level in LEVELS:
        for metric in ("peak_bytes", "width_bytes", "half_bytes"):
            penalty = [
                100 * (r[metric] / r["reference_bytes"] - 1)
                for r in grid
                if r["levels"] == level
            ]
            print(
                level,
                metric,
                "ties",
                penalty.count(0),
                "median/max %",
                median(penalty),
                max(penalty),
            )
    for layout in j.LAYOUTS:
        subset = [r for r in results if r["layout"] == layout]
        opt = [r for r in subset if r["method"] == "optimal"]
        print(layout, "certificates", len(opt))
        for method in ("greedy", "reserve"):
            selected = [r for r in subset if r["method"] == method]
            gaps = [o["users"] - r["users"] for o, r in zip(opt, selected, strict=True)]
            print(method, "equal", gaps.count(0), "max gap", max(gaps))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--solve", action="store_true")
    args = cli.parse_args()
    main(args.out, args.solve)
