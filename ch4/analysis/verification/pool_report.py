"""Verify admissions, seat reuse, scheduling and paired old-user windows on CPU."""

import argparse
import csv
import gzip
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "verification"))

from joint_replay import (
    DATA,
    GPUS,
    GUARD,
    MAPPING,
    MODELS,
    PERIOD,
    VIEWS,
    catalogue,
    digest,
    quantile,
    read,
    require,
    sources,
    table_bytes,
)
from pool_replay import (
    OLD,
    RULES,
    SEEDS,
    SEGMENT,
    SIZES,
    WINDOW,
    instructions,
    pool_sources,
    schedule,
)

PAIRS = ((0, 1), (2, 3), (2, 3), (0, 1))
SEATS = (21, 17, 22, 17)
LIMIT = 68
FILES = (
    "config.json",
    "plans.csv",
    "audit.csv",
    "frames.csv.gz",
    "summary.csv",
    "users.csv.gz",
)


def geometry_bytes():
    models = read(MODELS / "models.csv")
    background = [0] * 4
    for model, placement in zip(models, read(MAPPING), strict=True):
        require(model["model"] == placement["model"], "model order")
        for g in GPUS:
            if model["model"] == "REGIS" or str(g) in (
                placement["first"],
                placement["second"],
            ):
                background[g] += int(model["cell_bytes"])
    return background


def audit(folder):
    background = geometry_bytes()
    sizes = [sum(view[0].sizes) // 2 for view in catalogue()["pair"]]
    checks = 0
    rows = read(folder / "audit.csv")
    for g, row in zip(GPUS, rows, strict=True):
        r = {k: int(x) for k, x in row.items()}
        views = [v for v, pair in enumerate(PAIRS) if g in pair]
        base = 17 * sum(sizes[v] for v in views)
        used = sum(SEATS[v] * sizes[v] for v in views)
        require(
            (r["gpu"], r["models"], r["background"]) == (g, 31, background[g])
            and r["base_bytes"] == base
            and r["pool_bytes"] == used <= min(12_000_000_000, r["free_before"] - GUARD)
            and r["free_after"] >= GUARD,
            ("physical table inventory", g),
        )
        require(
            r["checks"] == SEGMENT * sum(SEATS[v] for v in views) and not r["errors"],
            ("image audit", g),
        )
        checks += r["checks"]
    return checks


def select(people, applicants, rule):
    # Rank within each view, then merge by application order. The worker instead
    # scans free slots per arrival. At most 20 newcomers may be active at once.
    by_view = [[u for u in applicants if people[u][0] == v] for v in range(4)]
    slots = [list(range(OLD + v, 68, 4)) for v in range(4)]
    slots[0].extend(range(68, 72))
    slots[2].extend(range(72, 77))
    possible = {}
    for v, users in enumerate(by_view):
        require(len(slots[v]) + OLD // 4 == SEATS[v], "view capacity")
        possible.update(zip(users, slots[v]))
    original = sorted(u for u, s in possible.items() if s < 68)[: LIMIT - OLD]
    if rule == "fixed":
        chosen = original
    elif rule == "expanded":
        chosen = sorted(possible)[: LIMIT - OLD]
    else:
        chosen = (original + sorted(set(possible) - set(original)))[: LIMIT - OLD]
        require(set(original) <= set(chosen), "incumbent admission displaced")
    if rule != "fixed":
        require(
            len(chosen)
            == min(
                LIMIT - OLD,
                sum(
                    min(len(users), SEATS[v] - OLD // 4)
                    for v, users in enumerate(by_view)
                ),
            ),
            "admission bound",
        )
    return {u: possible[u] for u in chosen}, set(original)


def tick_times(rows, block, trial, tick, seats, last):
    active = sorted(seats)
    batch = [next(rows) for _ in active]
    queue = [0] * 4
    result = {}
    for j in range(len(active)):
        pos = (tick % SEGMENT + j) % len(active)
        u = active[pos]
        view, phase = trial.people[u]
        camera = (phase + (tick if u < OLD else tick % WINDOW)) % SEGMENT
        first = tick % SEGMENT + j
        g = min(PAIRS[view], key=lambda card: (queue[card], (card - first) % 4))
        r = batch[pos]
        require(
            list(map(int, r[:7])) == [block, tick, u, seats[u], camera, g, queue[g]],
            ("user, slot or GPU order", block, tick, u),
        )
        queue[g] += 1
        start, end = map(float, r[7:])
        require(
            0 <= start <= end
            and math.isfinite(end)
            and tick * PERIOD + start + 2e-6 >= last[g],
            ("GPU time", block, tick, u),
        )
        last[g] = tick * PERIOD + end
        result[u] = end
    return result


def late(times):
    return sum(t > PERIOD for t in times)


def replay(rows, block, trial):
    old = {u: u for u in range(OLD)}
    last = [0.0] * 4
    before = [
        tick_times(rows, block, trial, tick, old, last) for tick in range(SEGMENT)
    ]
    first = OLD
    for i, size in enumerate(trial.sizes):
        applicants = range(first, first + size)
        first += size
        chosen, original = select(trial.people, applicants, trial.rule)
        seats = old | chosen
        a = i * WINDOW
        baseline = before[a : a + WINDOW]
        after = [
            tick_times(rows, block, trial, tick, seats, last)
            for tick in range(SEGMENT + a, SEGMENT + a + WINDOW)
        ]
        metadata = {
            "block": block,
            "seed": trial.seed,
            "rule": trial.rule,
            "window": i,
            "arrivals": size,
        }
        users = []
        for u in [*old, *applicants]:
            pre = [row[u] for row in baseline] if u in old else []
            post = [row[u] for row in after] if u in seats else []
            users.append(
                dict(
                    **metadata,
                    user=u,
                    view=VIEWS[trial.people[u][0]],
                    old=int(u in old),
                    accepted_fixed=int(u in old or u in original),
                    slot=seats.get(u, -1),
                    late_before=late(pre) if pre else "",
                    p99_before_ms=quantile(pre, 99) if pre else "",
                    late=late(post) if post else "",
                    p99_ms=quantile(post, 99) if post else "",
                    on_time=len(post) - late(post),
                )
            )
        pre = [row[u] for row in baseline for u in old]
        post = [row[u] for row in after for u in old]
        new = [row[u] for row in after for u in chosen]
        success = not late(new) and not late(post)
        summary = dict(
            **metadata,
            admitted=len(chosen),
            rejected=size - len(chosen),
            displaced=len(original - chosen.keys()),
            added=len(chosen.keys() - original),
            recovered=(
                len(chosen) - len(original)
                if trial.rule == "preserve" and success
                else 0
            ),
            old_late_before=late(pre),
            old_late=late(post),
            old_worst_late=max(r["late"] for r in users[:OLD]),
            new_late=late(new),
            on_time_new=len(new) - late(new),
            on_time_all=len(post) + len(new) - late(post) - late(new),
            old_p99_before_ms=quantile(pre, 99),
            old_p99_ms=quantile(post, 99),
            new_p99_ms=quantile(new, 99),
            max_ms=max(pre + post + new),
            passed=int(success),
        )
        yield summary, users


def records(items):
    return table_bytes([list(items[0]), *(list(x.values()) for x in items)])


def verify(folder, save=False):
    config = json.loads((folder / "config.json").read_text())
    require(
        config["sources"] == sources() | pool_sources(), "sources or inputs changed"
    )
    trials = list(schedule())
    _, manifest = instructions(trials)
    require(
        (folder / "plans.csv").read_bytes() == table_bytes(manifest),
        "application order or trajectory changed",
    )
    checks = audit(folder)
    summary, users = [], []
    with gzip.open(folder / "frames.csv.gz", "rt") as stream:
        rows = csv.reader(stream)
        require(
            next(rows)
            == [
                "block",
                "tick",
                "user",
                "slot",
                "camera",
                "gpu",
                "position",
                "start_ms",
                "end_ms",
            ],
            "frame header",
        )
        for b, trial in enumerate(trials):
            for result, sessions in replay(rows, b, trial):
                summary.append(result)
                users.extend(sessions)
        require(next(rows, None) is None, "extra measurements")
    verify_records(folder, FILES, summary, users, save)
    print(
        "checks, trials, frames, late, max ms",
        checks,
        len(trials),
        sum((2 * OLD + r["admitted"]) * WINDOW for r in summary),
        sum(r["old_late_before"] + r["old_late"] + r["new_late"] for r in summary),
        max(r["max_ms"] for r in summary),
    )
    return summary, users


def verify_records(folder, files, summary, users, save):
    for name, items in (("summary.csv", summary), ("users.csv.gz", users)):
        path = folder / name
        raw = records(items)
        if save:
            with path.open("xb") as stream:
                stream.write(
                    gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw
                )
        actual = path.read_bytes()
        require(
            (gzip.decompress(actual) if name.endswith(".gz") else actual) == raw, name
        )
    sums = "".join(f"{digest(folder / name)}  {name}\n" for name in files)
    if save:
        with (folder / "SHA256SUMS").open("x") as stream:
            stream.write(sums)
    require((folder / "SHA256SUMS").read_text() == sums, "digest mismatch")


def describe(summary, users):
    print(
        "arrivals rule admitted rejected displaced added recovered pass old_late_before",
        "old_late worst_old new_late new% all% med_old_p99_before after delta med_new_p99",
    )
    for size in (*SIZES, None):
        for rule in RULES:
            subset = [
                r
                for r in summary
                if r["rule"] == rule and (size is None or r["arrivals"] == size)
            ]

            def total(key, items=subset):
                return sum(r[key] for r in items)

            print(
                size,
                rule,
                *(
                    total(key)
                    for key in (
                        "admitted",
                        "rejected",
                        "displaced",
                        "added",
                        "recovered",
                        "passed",
                        "old_late_before",
                        "old_late",
                    )
                ),
                max(r["old_worst_late"] for r in subset),
                total("new_late"),
                round(100 * total("on_time_new") / (total("arrivals") * WINDOW), 4),
                round(
                    100
                    * total("on_time_all")
                    / ((total("arrivals") + OLD * len(subset)) * WINDOW),
                    4,
                ),
                median(r["old_p99_before_ms"] for r in subset),
                median(r["old_p99_ms"] for r in subset),
                round(
                    median(r["old_p99_ms"] - r["old_p99_before_ms"] for r in subset), 6
                ),
                median(r["new_p99_ms"] for r in subset),
            )
    for rule in RULES:
        new = [r for r in users if r["rule"] == rule and not r["old"]]
        print(
            rule,
            "demand/served by view",
            Counter(r["view"] for r in new),
            Counter(r["view"] for r in new if r["slot"] >= 0),
        )


def paired(values, statistic=median):
    """Two-sided percentile interval. One value per seed, never per frame."""
    rng = random.Random(20270104)
    sample = sorted(
        statistic(rng.choices(values, k=len(values))) for _ in range(10_000)
    )
    return tuple(round(x, 6) for x in (statistic(values), sample[249], sample[9749]))


def contrasts(summary):
    records = {(r["seed"], r["arrivals"], r["rule"]): r for r in summary}
    require(len(records) == len(SEEDS) * len(SIZES) * len(RULES), "paired windows")
    for seed in SEEDS:
        for size in SIZES:
            a, b, c = [records[seed, size, rule] for rule in RULES]
            require(
                b["admitted"] == c["admitted"] == a["admitted"] + c["added"]
                and c["displaced"] == 0,
                "non-nested admission",
            )
    for size in SIZES:
        for rule in RULES:
            rows = [records[seed, size, rule] for seed in SEEDS]
            print(
                size,
                rule,
                "old p99 change (ms)",
                paired([r["old_p99_ms"] - r["old_p99_before_ms"] for r in rows]),
            )
    for rule in RULES[1:]:
        for metric, denom in (
            ("on_time_new", sum(SIZES)),
            ("on_time_all", sum(SIZES) + OLD * len(SIZES)),
        ):
            diffs = [
                sum(
                    records[seed, s, rule][metric] - records[seed, s, "fixed"][metric]
                    for s in SIZES
                )
                * 100
                / (denom * WINDOW)
                for seed in SEEDS
            ]
            print(
                rule, metric, "vs fixed (pp)", paired(diffs, lambda x: sum(x) / len(x))
            )
        # Each seed contributes the median difference across its three batch sizes.
        diffs = [
            median(
                records[seed, s, rule]["old_p99_ms"]
                - records[seed, s, "fixed"]["old_p99_ms"]
                for s in SIZES
            )
            for seed in SEEDS
        ]
        print(rule, "old p99 vs fixed (ms)", paired(diffs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=DATA / "pool-replay")
    cli.add_argument(
        "--save", action="store_true", help="write new summary and checksums"
    )
    args = cli.parse_args()
    summary, users = verify(args.folder, args.save)
    describe(summary, users)
    contrasts(summary)
