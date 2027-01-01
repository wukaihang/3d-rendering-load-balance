"""Pack the same REGIS view sequence under per-GPU and shared byte caps."""

import argparse
import csv
from collections import Counter
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

from verify_cover import DATA, EVENTS, GRID, SCENE, budgets
from verify_ranges import digest, grouped, require, storage

VIEWS = ("P1", "P4", "Q1", "Q4")
LAYOUTS = ("pair", "split", "joint")
GPUS = range(4)
MAX_USERS = 80
ADMISSION = DATA / "admission.csv"
MB = 1_000_000


class Choice(NamedTuple):
    cut: int
    mask: int
    sizes: tuple[int, ...]


def conditions():
    # Keep the 256 MiB guard and actual card asymmetry of the admission run.
    by_quota = grouped(ADMISSION, ("quota_gb",))
    for mb in (500, 750, 1000, 1250, 9000, 10000, 11000, 12000):
        caps = (mb * MB,) * 4
        if mb >= 9000:
            rows = by_quota[str(mb // 1000),]
            require(len(rows) == 5, "missing layout")
            for i, r in enumerate(rows):
                limits = tuple(int(r[f"limit{g}"]) for g in GPUS)
                expected = tuple(
                    min(mb * MB, int(r[f"free{g}"]) - (256 << 20)) for g in GPUS
                )
                require(limits == expected and int(r["models"]) == 31, "quota input")
                require(i == 0 or limits == caps, "inconsistent quota")
                caps = limits
        yield mb, caps, sum(caps)
        if mb == 12000:
            yield mb, caps, 40_000 * MB


def catalogue():
    data = grouped(EVENTS, SCENE)
    result = {layout: [] for layout in LAYOUTS}
    for view in VIEWS:
        cost = budgets(data["REGIS", view, "0"])["exact"]
        cuts = range(1, GRID)
        best = min(cuts, key=lambda j: max(cost[0, j], cost[j, GRID]))
        for layout, allowed in zip(LAYOUTS, ([GRID], [best], cuts), strict=True):
            choices = []
            for cut in allowed:
                left = cost[0, cut]
                right = 0 if cut == GRID else cost[cut, GRID]
                for mask in (3, 5, 6, 9, 10, 12):
                    sizes = tuple(left if mask & (1 << g) else right for g in GPUS)
                    choices.append(Choice(cut, mask, sizes))
            result[layout].append(choices)
    return result


def lower_bounds(options):
    cheapest = [min(sum(p.sizes) for p in choices) for choices in options]
    total = [0]
    for u in range(MAX_USERS):
        total.append(total[-1] + cheapest[u % 4])
    return total


def fits(used, caps, total):
    return sum(used) <= total and all(used[g] <= caps[g] for g in GPUS)


def greedy(options, n, caps, total, reserve=False):
    # Largest minimum per-card peak first. Among equally cheap feasible
    # options prefer the smallest peak fraction of the four physical caps.
    peak = [min(max(p.sizes) for p in choices) for choices in options]
    minimum = [min(min(p.sizes) for p in choices) for choices in options]
    pending = sum(minimum[u % 4] for u in range(n)) if reserve else 0
    plan = [None] * n
    used = (0,) * 4
    for u in sorted(range(n), key=lambda i: -peak[i % 4]):
        if reserve:
            pending -= minimum[u % 4]
        available = tuple(cap - pending for cap in caps)
        winner = None
        for p in options[u % 4]:
            updated = tuple(used[g] + p.sizes[g] for g in GPUS)
            if not fits(updated, available, total):
                continue
            fractions = [updated[g] / caps[g] for g in GPUS]
            score = sum(updated), max(fractions), sum(x * x for x in fractions), p
            if winner is None or score < winner[0]:
                winner = score, p, updated
        if winner is None:
            return None
        _, plan[u], used = winner
    return plan


def integer_plan(options, n, caps, total):
    """Integer counts by view and physical assignment. Same-view users are interchangeable."""
    import highspy as hi

    counts = Counter(i % 4 for i in range(n))
    # If all cheapest choices fit together, the sum of individual minima
    # certifies optimality. Otherwise allow every distinct four-card vector.
    for cheapest_only in (True, False):
        model = hi.Highs()
        for key, value in (
            ("output_flag", False),
            ("threads", 1),
            ("mip_rel_gap", 0.0),
            ("mip_abs_gap", 0.0),
        ):
            require(model.setOptionValue(key, value) == hi.HighsStatus.kOk, key)
        entries = []
        for v, count in counts.items():
            least = min(sum(p.sizes) for p in options[v])
            distinct = {}
            for p in options[v]:
                if not cheapest_only or sum(p.sizes) == least:
                    distinct.setdefault(p.sizes, p)
            variables = []
            for p in distinct.values():
                x = model.addIntegral(lb=0, ub=count)
                variables.append(x)
                entries.append((v, p, x))
            model.addConstr(model.qsum(variables) == count)
        # Scale the model to MB, then check every decision again in integer bytes.
        for g in GPUS:
            model.addConstr(
                model.qsum(p.sizes[g] / MB * x for _, p, x in entries) <= caps[g] / MB
            )
        cost = model.qsum(sum(p.sizes) / MB * x for _, p, x in entries)
        model.addConstr(cost <= total / MB)
        model.minimize(cost)
        status = model.getModelStatus()
        if status == hi.HighsModelStatus.kInfeasible:
            continue
        require(status == hi.HighsModelStatus.kOptimal, status)
        assignment = [[] for _ in VIEWS]
        for v, p, x in entries:
            value = model.val(x)
            require(
                abs(value - round(value)) < 1e-6 and value >= -1e-6, "integer count"
            )
            assignment[v].extend([p] * round(value))
        require(
            all(len(assignment[v]) == counts[v] for v in range(len(VIEWS))),
            "view counts",
        )
        return [assignment[u % 4][u // 4] for u in range(n)]
    return None


def largest(options, caps, total, method):
    # A heuristic can fail non-monotonically. Check all longer prefixes down
    # from the total-byte upper bound, without assuming monotonicity.
    lower = lower_bounds(options)
    for n in range(MAX_USERS, 0, -1):
        if lower[n] <= total:
            plan = method(options, n, caps, total)
            if plan is not None:
                return plan
    return []


def record(mb, caps, total, layout, method, options, plan):
    require(len(plan) <= MAX_USERS, "prefix length")
    used = [0] * 4
    empty = 0
    for u, p in enumerate(plan):
        require(p in options[u % 4], (layout, u, "invalid cut or card pair"))
        require(p.mask.bit_count() == 2, "card pair")
        for g in GPUS:
            used[g] += p.sizes[g]
        empty += storage(0) in p.sizes
    require(fits(used, caps, total), "quota exceeded")
    lower = lower_bounds(options)
    return dict(
        quota_mb=mb,
        total_limit=total,
        layout=layout,
        method=method,
        users=len(plan),
        total_bytes=sum(used),
        peak_bytes=max(used),
        **{f"gpu{g}": used[g] for g in GPUS},
        empty_side=empty,
        upper_users=max(n for n, b in enumerate(lower) if b <= total),
        lower_bytes=lower[len(plan)],
        plan=" ".join(f"{p.cut}/{p.mask}" for p in plan),
    )


def cases():
    options = catalogue()
    for mb, caps, total in conditions():
        for layout, method in product(LAYOUTS, METHODS):
            yield mb, caps, total, layout, method, options[layout]


METHODS = {
    "greedy": greedy,
    "reserve": partial(greedy, reserve=True),
    "optimal": integer_plan,
}


def solve(path):
    import highspy

    version = highspy.Highs().version()
    rows = []
    for case in cases():
        mb, caps, total, layout, method, options = case
        plan = largest(options, caps, total, METHODS[method])
        row = record(*case, plan)
        print(
            mb,
            total,
            layout,
            method,
            row["users"],
            row["total_bytes"],
            row["empty_side"],
            flush=True,
        )
        rows.append(
            dict(
                row,
                highs=version,
                events_sha256=digest(EVENTS),
                admission_sha256=digest(ADMISSION),
            )
        )
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def byte_bound(options, n, caps):
    """Necessary conditions using integer bytes only, independent of HiGHS."""
    counts = Counter(u % 4 for u in range(n))
    minimum = [min(min(p.sizes) for p in choices) for choices in options]
    mandatory = sum(counts[v] * minimum[v] for v in counts)
    if mandatory > min(caps):
        return None
    # A table of size t occupies one of at most floor(cap / t) slots.
    # Count the minimum number of such tables in each user's legal options.
    feasible = {}
    for v in counts:
        available = [cap - mandatory + minimum[v] for cap in caps]
        feasible[v] = [
            p for p in options[v] if all(p.sizes[g] <= available[g] for g in GPUS)
        ]
        if not feasible[v]:
            return None
    bound = sum(counts[v] * min(sum(p.sizes) for p in feasible[v]) for v in counts)
    if bound > sum(caps):
        return None
    if all(len(choices) == 6 for choices in options):
        # With one cut or two full copies only the card permutation can vary.
        tables = [
            t
            for v, count in counts.items()
            for t in feasible[v][0].sizes
            for _ in range(count)
            if t
        ]
        for threshold in set(tables):
            if sum(t >= threshold for t in tables) > sum(c // threshold for c in caps):
                return None
    return bound


def verify(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    references = {}
    for case, row in zip(cases(), rows, strict=True):
        mb, caps, total, layout, method, options = case
        lookup = [{(p.cut, p.mask): p for p in choices} for choices in options]
        plan = [
            lookup[u % 4][tuple(map(int, token.split("/")))]
            for u, token in enumerate(row["plan"].split())
        ]
        expected = record(*case, plan)
        require(
            all(row[k] == str(v) for k, v in expected.items()),
            (mb, layout, "assignment"),
        )
        require(
            row["events_sha256"] == digest(EVENTS)
            and row["admission_sha256"] == digest(ADMISSION),
            "input digest",
        )
        if method != "optimal":
            require(
                plan == largest(options, caps, total, METHODS[method]),
                "greedy assignment",
            )
            references[method] = len(plan)
        else:
            require(
                len(plan) >= max(references.values()), "solver count below heuristic"
            )
            require(
                byte_bound(options, len(plan), caps) == expected["total_bytes"],
                (mb, layout, "minimum byte count not certified"),
            )
            bound = byte_bound(options, len(plan) + 1, caps)
            require(
                bound is None or bound > total or len(plan) == MAX_USERS,
                (mb, layout, "longer prefix not ruled out"),
            )
            print(
                mb,
                total,
                layout,
                references,
                "optimal",
                len(plan),
                "bound",
                row["upper_users"],
                "bytes",
                row["total_bytes"],
                "empty",
                row["empty_side"],
            )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, nargs="?", default=DATA / "joint.csv")
    cli.add_argument(
        "--solve", action="store_true", help="use HiGHS and write a new results file"
    )
    args = cli.parse_args()
    if args.solve:
        solve(args.file)
    verify(args.file)
