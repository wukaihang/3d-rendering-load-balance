"""Reproduce the two-replica experiment and check every routing and input decision."""

import csv
import gzip
import io
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "model-library-31"))

from experiment import (
    BUDGET,
    GPUS,
    HERE,
    LENGTH,
    METHODS,
    PLACEMENT_MARGIN,
    POLICIES,
    TRACE,
    check,
    coefficients,
    digest,
    placement,
    plans,
    read,
)


def percentile(values, q):
    v = sorted(values)
    rank = (len(v) - 1) * q
    a = int(rank)
    return v[a] + (rank - a) * (v[min(a + 1, len(v) - 1)] - v[a])


def next_block(reader, index):
    k, rows = next(reader)
    check(int(k) == index, "unexpected block")
    return list(rows)


def verify_load(schedules, coeff):
    """Rebuild the peak from final assignments, ignoring scheduler state."""
    peak = max(
        sum(
            coeff[user, method][int((tick + shift) % LENGTH != 0)]
            for user, method, shift in jobs
        )
        for jobs in schedules
        for tick in range(LENGTH)
    )
    check(peak <= BUDGET - PLACEMENT_MARGIN + 1e-9, ("per-GPU budget", peak))
    return peak


def verify(folder, policies=None, reps=3, modes=None):
    expected_blocks = (
        reps
        * len(POLICIES if policies is None else policies)
        * (2 if modes is None else len(modes))
    )
    items = read(HERE / "models.csv")
    mapping = placement(items)
    actual = read(folder / "placement.csv")
    check(
        actual
        == [
            {
                "user": str(i),
                "model": row["model"],
                "first": str(mapping[i][0]),
                "second": str(mapping[i][1]),
            }
            for i, row in enumerate(items)
        ],
        "placement mismatch",
    )
    sources = (folder / "environment.txt").read_text()
    if "FEASIBLE_MARGIN=" in sources:
        check(
            f"FEASIBLE_MARGIN={PLACEMENT_MARGIN}" in sources.splitlines(),
            "wrong margin",
        )
    for path in (
        TRACE,
        HERE / "models.csv",
        HERE / "library.cu",
        HERE / "experiment.py",
    ):
        check(f"{digest(path)}  {path.name}" in sources, path)
    for i, row in enumerate(items):
        n = int(row["quads"])
        check(
            len(set(mapping[i])) == 2
            and int(row["triangles"]) == 2 * n
            and int(row["static_bytes"]) == n * 20 + ((n + 127) // 128) * 28
            and int(row["cell_bytes"]) == n * 20,
            row["model"],
        )
    total = sum(int(r["static_bytes"]) for r in items)
    print("Library", len(items), "models,", total, "static bytes")
    for g in GPUS:
        inv = read(folder / f"{g}.inventory.csv")
        local = [i for i in mapping if g in mapping[i]]
        check(
            [r["model"] for r in inv] == [items[i]["model"] for i in local],
            "wrong resident set",
        )
        check(all(int(row["checked_frames"]) == 12 for row in inv), "pixel audit")
        size = sum(int(items[i]["static_bytes"]) for i in local)
        samples = read(folder / f"{g}.memory.csv")
        check(
            [int(r["block"]) for r in samples] == list(range(-1, expected_blocks)),
            "memory sample count",
        )
        cap = int(inv[0]["total_bytes"])
        used = max(int(r["used_bytes"]) for r in samples)
        # The 31-object catalogue is smaller than one device; two copies and
        # private state still occupy four devices, but the whole catalogue
        # need not exceed one device's capacity.
        check(size < used < cap, "capacity regime")
        print(
            "GPU",
            g,
            "copies",
            len(inv),
            "static",
            size,
            "sample",
            used,
            "capacity",
            cap,
        )
    # The controller reads the uncompressed P files before archiving them.
    with TemporaryDirectory() as tmp:
        for g in GPUS:
            path = Path(tmp) / f"{g}.calibration.csv"
            with gzip.open(folder / (path.name + ".gz"), "rb") as stream:
                path.write_bytes(stream.read())
        coeff = coefficients(Path(tmp), items, mapping)
    out = io.StringIO()
    table = csv.writer(out, lineterminator="\n")
    table.writerow(
        [
            "block",
            "round",
            "mode",
            "policy",
            "subset",
            "users",
            "table_users",
            "frames",
            "p95_ms",
            "p99_ms",
            "start_p99_ms",
            "update_p99_ms",
            "max_ms",
            "late_60",
            "late_8",
            "worst_user_late_60",
            "users_above_1pct",
            "service_ms",
            "max_worker_ms",
        ]
    )
    with ExitStack() as stack:

        def blocks(path):
            stream = stack.enter_context(gzip.open(folder / path, "rt"))
            return groupby(csv.DictReader(stream), lambda row: row["block"])

        bindings = blocks("bindings.csv.gz")
        log = [blocks(f"{g}.frames.csv.gz") for g in GPUS]
        for index, rep, mode, policy, schedules in plans(
            items, mapping, coeff, reps=reps, modes=modes, policies=policies
        ):
            if policy == "feasible":
                peak = verify_load(schedules, coeff)
                print("planned peak (ms)", index, mode, round(peak, 6))
            assigned = next_block(bindings, index)
            expected = [
                [str(x) for x in (index, rep, mode, policy, g, i, METHODS[j], s)]
                for g in GPUS
                for i, j, s in schedules[g]
            ]
            check(
                [list(r.values()) for r in assigned] == expected,
                "binding differs from P decision",
            )
            check(
                sorted(i for a in schedules for i, j, s in a)
                == list(range(len(items))),
                "missing user",
            )
            frames = []
            for g in GPUS:
                rows = next_block(log[g], index)
                schedule = schedules[g]
                check(len(rows) == 180 * len(schedule), "frame count")
                previous = 0
                for pos, row in enumerate(rows):
                    t, k = divmod(pos, len(schedule))
                    i, j, phase = schedule[(k + t + rep) % len(schedule)]
                    f = (t + phase) % 180
                    check(
                        [int(row[x]) for x in ("tick", "slot", "user", "input")]
                        == [t, k, i, f]
                        and g in mapping[i]
                        and row["method"] == METHODS[j],
                        "ineligible input",
                    )
                    start, end = float(row["start_ms"]), float(row["end_ms"])
                    check(
                        0 <= start <= end and t * BUDGET + start + 0.00001 >= previous,
                        "GPU frame overlap",
                    )
                    previous = t * BUDGET + end
                    frames.append((i, g, j, f % LENGTH == 0, end - start, end))
            for group in ("all", "multi", "single"):
                subset = [
                    r
                    for r in frames
                    if group == "all"
                    or (items[r[0]]["source"] in ("BEM", "USM", "OMM"))
                    == (group == "single")
                ]
                delays = [r[-1] for r in subset]
                check(len(delays) % 180 == 0, "segment count")
                if not delays:
                    # The 31-object catalog contains only multi-layer models.
                    continue
                late = Counter(r[0] for r in subset if r[-1] > BUDGET)
                service = [sum(r[-2] for r in subset if r[1] == g) for g in GPUS]
                quantiles = [
                    percentile(delays, 0.95),
                    percentile(delays, 0.99),
                    *(
                        percentile([r[-1] for r in subset if r[3] == s], 0.99)
                        for s in (True, False)
                    ),
                    max(delays),
                ]
                table.writerow(
                    [
                        index,
                        rep,
                        mode,
                        policy,
                        group,
                        len(delays) // 180,
                        len({r[0] for r in subset if r[2] == 1}),
                        len(delays),
                        *(f"{v:.6f}" for v in quantiles),
                        sum(late.values()),
                        sum(t > 8 for t in delays),
                        max(late.values(), default=0),
                        sum(n / 180 > 0.01 for n in late.values()),
                        f"{sum(service):.6f}",
                        f"{max(service):.6f}",
                    ]
                )
        for src in [bindings, *log]:
            check(next(src, None) is None, "extra block")
    return out.getvalue()


def overview(text):
    groups = defaultdict(list)
    for r in csv.DictReader(io.StringIO(text)):
        if r["subset"] == "all":
            groups[r["mode"], r["policy"]].append(r)
    print(
        "mode policy median(table_users, p95, p99, late%, service, max_worker, affected_users), late counts"
    )
    for key, rows in sorted(groups.items()):
        check(len(rows) == 3, "missing round")
        measures = (
            "table_users",
            "p95_ms",
            "p99_ms",
            "late_60",
            "service_ms",
            "max_worker_ms",
            "users_above_1pct",
        )
        values = [
            statistics.median(
                float(row[k]) / (int(row["frames"]) / 100 if k == "late_60" else 1)
                for row in rows
            )
            for k in measures
        ]
        print(*key, *(round(v, 3) for v in values), [int(r["late_60"]) for r in rows])


if __name__ == "__main__":
    args = sys.argv[1:]
    directory = Path(args[0]) if args else HERE / "记录"
    policies = None
    reps = 3
    modes = None
    rest = args[1:]
    if "--policies" in rest:
        policies = rest[rest.index("--policies") + 1].split(",")
    if "--reps" in rest:
        reps = int(rest[rest.index("--reps") + 1])
    if "--modes" in rest:
        modes = rest[rest.index("--modes") + 1].split(",")
    result = verify(directory, policies=policies, reps=reps, modes=modes)
    dest = directory / "summary.csv"
    if len(sys.argv) > 1 and not dest.exists() and "--check-only" not in rest:
        dest.write_text(result)
    else:
        check(dest.read_text() == result, "recomputed summary differs")
    overview(result)
