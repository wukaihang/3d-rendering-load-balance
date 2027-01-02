"""Measure first and end-of-view repayment on matched, verified duration logs."""

import argparse
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median
from zipfile import ZipFile

CH4 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CH4 / "tests/supplement"))

import verify_study as v
from replay import check, d, record_reader, rounded


def timings(folder, row, count):
    path = folder / f"{int(row['block']):04d}.zip"
    check(d.digest(path) == row["sha256"], "duration log changed")
    costs = [[] for _ in range(count)]
    builds = [[] for _ in range(count)]
    with ZipFile(path) as archive:
        for gpu in d.GPUS:
            frames = record_reader(
                archive, gpu, "frames", "tick,session,input,table,build,start_ms,end_ms"
            )
            for tick, session, _, _, build, begin, end in frames:
                sid = int(session)
                check(int(tick) == len(costs[sid]), "missing or repeated frame")
                costs[sid].append(float(end) - float(begin))
                if build == "1":
                    builds[sid].append(int(tick))
    check(all(len(s) == d.FRAMES for s in costs), "partial trajectory")
    return costs, builds


def events(segments, shift, key, costs, builds):
    # Skip a truncated first/last view even if the build itself is visible.
    starts = {}
    offset = 0
    for length in segments:
        starts[offset] = length
        offset += length
    first = -shift
    while first < len(costs):
        length = starts[(first + shift) % d.FRAMES]
        end = first + length
        if first >= 0 and end <= len(costs):
            selected = [k for k in builds if first <= k < end]
            check(len(selected) <= 1, "more than one build in view")
            if selected:
                start = selected[0]
                key_sum = table_sum = 0.0
                crossing = 0
                for i in range(start, end):
                    key_sum += key[i]
                    table_sum += costs[i]
                    if not crossing and key_sum > table_sum:
                        crossing = i - start + 1
                yield length, start - first, crossing, key_sum - table_sum
        first = end


def measure(folder, pilot):
    config, _, jobs = v.manifest(folder, allow_pilot=pilot)
    check(config["study"] == "duration" and bool(config.get("pilot")) == pilot, "study")
    summaries = d.read(folder / "summary.csv")
    if not pilot:
        target = d.RESULTS / "duration"
        v.check_hashes(target)
        for name in ("config.json", "blocks.csv", "summary.csv"):
            check(d.digest(target / name) == d.digest(folder / name), name)
    check(len(summaries) == len(jobs), "missing summary")
    groups = defaultdict(list)
    for _, group in groupby(jobs, lambda x: (x[0].seed, x[0].mode, x[0].workload)):
        trials = {trial.policy: (trial, row) for trial, row in group}
        check(set(trials) == set(d.MAIN), "missing paired trial")
        base, baseline = trials.pop("key")
        key, _ = timings(folder, baseline, base.users)
        segments = d.lengths(base)
        visits = d.visits(config, base)
        for trial, row in trials.values():
            check(
                visits == d.visits(config, trial) and segments == d.lengths(trial),
                "different trajectory",
            )
            costs, builds = timings(folder, row, trial.users)
            complete = unpaid = 0
            for sid, visit in enumerate(visits):
                for length, age, first, net in events(
                    segments, visit.shift, key[sid], costs[sid], builds[sid]
                ):
                    complete += 1
                    unpaid += net <= 0
                    groups[trial.mode, trial.workload, trial.policy, length].append(
                        (trial.seed, age, first, net)
                    )
            summary = summaries[int(row["block"])]
            check(
                int(summary["complete"]) == complete
                and int(summary["unpaid"]) == unpaid,
                ("repayment mismatch", row["block"]),
            )
    return groups


def tables(groups):
    totals, histogram = [], []
    for (mode, workload, policy, length), rows in sorted(groups.items()):
        label = {"mode": mode, "workload": workload, "policy": policy, "length": length}
        first = [k for _, _, k, _ in rows if k]
        unpaid = sum(net <= 0 for _, _, _, net in rows)
        totals.append(
            rounded(
                {
                    **label,
                    "seeds_with_build": len({r[0] for r in rows}),
                    "complete": len(rows),
                    "deferred": sum(age > 0 for _, age, _, _ in rows),
                    "never_positive": len(rows) - len(first),
                    "lost_after_crossing": unpaid - (len(rows) - len(first)),
                    "unpaid": unpaid,
                    "unpaid_pct": 100 * unpaid / len(rows),
                    "first_positive_median": median(first) if first else "",
                    "net_service_saved_ms": sum(net for _, _, _, net in rows),
                }
            )
        )
        bins = Counter((seed, age, k, int(net > 0)) for seed, age, k, net in rows)
        for (seed, age, k, positive), number in sorted(bins.items()):
            histogram.append(
                {
                    **label,
                    "seed": seed,
                    "build_age": age,
                    "first_positive": k,
                    "paid_at_end": positive,
                    "count": number,
                }
            )
    return {"payback": totals, "crossings": histogram}


def run(folder, out, pilot=False):
    data = tables(measure(folder, pilot))
    out.mkdir(exist_ok=True, parents=True)
    for key, rows in data.items():
        v.store(out / f"{key}.csv", v.csv_bytes(rows))
    return data["payback"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    print(v.csv_bytes(run(args.folder, args.out, args.pilot)).decode())
