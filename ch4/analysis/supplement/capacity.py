"""Lock user counts from development seeds before opening confirmation results."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "supplement"))

import verify_study as v
from replay import check, d


def highest(records):
    first, count = d.PROTOCOLS["coarse"][:2]
    required = set(range(first, first + count))
    by_size = defaultdict(dict)
    for row in records:
        seed, size = int(row["seed"]), int(row["users"])
        key = (row["policy"], size)
        check(
            seed in required and seed not in by_size[key],
            "unexpected development block",
        )
        by_size[key][seed] = int(row["users_over_1pct"]) == 0
    sizes = {n for _, n in by_size}
    check(set(by_size) == {(p, n) for p in d.MAIN for n in sizes}, "missing policy")
    check(
        all(set(votes) == required for votes in by_size.values()),
        "incomplete seed list",
    )
    return {
        p: max((n for n in sizes if all(by_size[p, n].values())), default=None)
        for p in d.MAIN
    }


def fine_points(coarse):
    points = set()
    for n in highest(coarse).values():
        # A strategy may fail even at 62. Check the gap above that point
        # as well, retaining nonmonotone results and the 31-model roster.
        n = n or min(d.COARSE)
        points.update(range(max(min(d.COARSE), n - 4), n + 16))
    return sorted(points.difference(d.COARSE))


def development(study):
    folder = d.RESULTS / study
    v.check_hashes(folder)
    return v.compact(folder)


def select(study):
    coarse = development("coarse")
    fine = fine_points(coarse)
    if study == "fine":
        return fine
    measured = development("fine")
    check(
        sorted({int(r["users"]) for r in measured}) == fine, "wrong development sizes"
    )
    locked = highest(coarse + measured)
    check(
        max(n for n in locked.values() if n is not None) < max([*fine, *d.COARSE]),
        "upper endpoint still passes, extend development scan",
    )
    if study == "boundary":
        return sorted({x for n in locked.values() if n is not None for x in (n, n + 1)})
    check(
        study == "capacity" and locked["rolling"] is not None,
        "no eligible rolling point",
    )
    return [locked["rolling"]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=["fine", "boundary", "capacity"])
    print(*select(cli.parse_args().study))
