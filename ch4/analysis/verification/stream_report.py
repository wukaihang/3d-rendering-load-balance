"""Reconstruct the admission trace and verify the matched device-copy control."""

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "verification"))

from joint_replay import (
    DATA,
    GPUS,
    GUARD,
    PERIOD,
    VIEWS,
    catalogue,
    quantile,
    read,
    require,
    sources,
    table_bytes,
)
from pool_report import PAIRS, geometry_bytes, late, paired, verify_records
from stream_replay import (
    COUNT,
    LIFETIME,
    MODES,
    SEEDS,
    TICKS,
    instructions,
    schedule,
    stream_sources,
)

BUDGET = (12_000_000_000,) * 3 + (11_500_000_000,)
FILES = (
    "config.json",
    "plans.csv",
    "audit.csv",
    "memory.csv",
    "decisions.csv",
    "ticks.csv",
    "frames.csv.gz",
    "summary.csv",
    "users.csv.gz",
)


def audit(folder):
    sizes = [sum(view[0].sizes) // 2 for view in catalogue()["pair"]]
    geometry = geometry_bytes()
    rows = read(folder / "audit.csv")
    keys = [(g, v) for g in GPUS for v in range(4) if g in PAIRS[v]]
    for (g, v), r in zip(keys, rows, strict=True):
        require(
            list(map(int, r.values())) == [g, 31, geometry[g], v, sizes[v], 180, 0],
            "source and device copy checks",
        )
    return sizes


def allocation(mode, counts, sizes):
    copies = [17] * 4 if mode.startswith("pool") else [1 + counts[v] for v in range(4)]
    return [sum(copies[v] * sizes[v] for v in range(4) if g in PAIRS[v]) for g in GPUS]


def reconstruct(block, trial, sizes, decisions):
    seed, mode, views = trial
    users = []
    active = {}
    base = allocation(mode, Counter(), sizes)
    peak = base.copy()
    batches = []
    for tick in range(TICKS):
        active = {u: s for u, s in active.items() if u // 2 + LIFETIME > tick}
        counts = Counter(views[u] for u in active)
        used = allocation(mode, counts, sizes)
        for u in range(2 * tick, min(COUNT, 2 * tick + 2)):
            v = views[u]
            reason, slot = 0, -1
            if len(active) >= 68:
                reason = 1
            elif mode != "warm" and counts[v] == (17 if mode == "pool17" else 16):
                reason = 3
            elif mode.startswith("warm") and any(
                used[g] + sizes[v] > BUDGET[g] for g in PAIRS[v]
            ):
                reason = 2
            if not reason:
                if mode.startswith("pool"):
                    occupied = {s for i, s in active.items() if views[i] == v}
                    slot = min(set(range(17 if mode == "pool17" else 16)) - occupied)
                counts[v] += 1
                active[u] = slot
                used = allocation(mode, counts, sizes)
                for g in GPUS:
                    peak[g] = max(peak[g], used[g])
                    require(peak[g] <= BUDGET[g], "logical budget")
            r = next(decisions)
            require(
                list(map(int, r.values())) == [block, u, v, reason, slot],
                ("admission", block, u),
            )
            users.append(
                {
                    "block": block,
                    "seed": seed,
                    "mode": mode,
                    "user": u,
                    "arrival": tick,
                    "view": VIEWS[v],
                    "reason": reason,
                    "slot": slot,
                }
            )
        batches.append(sorted(active))
    return users, batches, base, peak


def replay(rows, ticks, block, trial, batches, users):
    seed, mode, views = trial
    times = [[] for _ in users]
    admission, delay = [], []
    previous_end = 0.0
    for tick, active in enumerate(batches):
        t = next(ticks)
        entry, ready = float(t["entry_ms"]), float(t["ready_ms"])
        require(
            (int(t["block"]), int(t["tick"]), int(t["active"]))
            == (block, tick, len(active))
            and math.isfinite(ready)
            and 0 <= entry <= ready
            and tick * PERIOD + entry + 2e-6 >= previous_end,
            ("release or departure", block, tick),
        )
        admission.append(ready - entry)
        delay.append(entry)
        jobs = [next(rows) for _ in active]
        queues = [0] * 4
        last = [ready] * 4
        for j in range(len(active)):
            k = (tick + j) % len(active)
            u = active[k]
            g = min(PAIRS[views[u]], key=lambda rank: (queues[rank], (rank - j) % 4))
            r = jobs[k]
            require(
                list(map(int, r[:6])) == [block, tick, u, tick % 90, g, queues[g]],
                ("route or camera", block, tick, u),
            )
            queues[g] += 1
            start, end = map(float, r[6:])
            require(last[g] <= start <= end and math.isfinite(end), "per-card order")
            times[u].append(end)
            last[g] = end
        previous_end = tick * PERIOD + max(last)
    for user, seq in zip(users, times, strict=True):
        require(len(seq) == (0 if user["reason"] else LIFETIME), "truncated session")
        streaks = [
            sum(1 for _ in group)
            for failed, group in groupby(t > PERIOD for t in seq)
            if failed
        ]
        user.update(
            late=late(seq) if seq else "",
            max_streak=max(streaks, default=0) if seq else "",
            first_ms=seq[0] if seq else "",
            p99_ms=quantile(seq, 99) if seq else "",
            on_time=len(seq) - late(seq),
        )
    all_times = [t for seq in times for t in seq]
    return {
        "block": block,
        "seed": seed,
        "mode": mode,
        "admitted": sum(bool(seq) for seq in times),
        "rejected": sum(not seq for seq in times),
        "passed_users": sum(u["late"] == 0 for u in users),
        "active_peak": max(map(len, batches)),
        "frames": len(all_times),
        "late": late(all_times),
        "on_time": len(all_times) - late(all_times),
        "worst_late": max(late(seq) for seq in times),
        "max_streak": max(u["max_streak"] for u in users if not u["reason"]),
        "p99_ms": quantile(all_times, 99),
        "max_ms": max(all_times),
        "entry_p99_ms": quantile(delay, 99),
        "admission_p99_ms": quantile(admission, 99),
        "admission_max_ms": round(max(admission), 6),
    }


def verify(folder, save=False):
    config = json.loads((folder / "config.json").read_text())
    require(
        config["sources"] == sources() | stream_sources(), "sources or inputs changed"
    )
    trials = list(schedule())
    _, manifest = instructions(trials)
    require(
        (folder / "plans.csv").read_bytes() == table_bytes(manifest), "streams changed"
    )
    sizes = audit(folder)
    decisions, ticks, memory = (
        iter(read(folder / name))
        for name in ("decisions.csv", "ticks.csv", "memory.csv")
    )
    summary, users = [], []
    matched = {}
    with gzip.open(folder / "frames.csv.gz", "rt") as stream:
        rows = csv.reader(stream)
        require(
            next(rows)
            == [
                "block",
                "tick",
                "user",
                "camera",
                "gpu",
                "position",
                "start_ms",
                "end_ms",
            ],
            "frame header",
        )
        for b, trial in enumerate(trials):
            seed, mode, _ = trial
            sessions, batches, base, peak = reconstruct(b, trial, sizes, decisions)
            if mode.endswith("16"):
                require(
                    matched.setdefault(seed, batches) == batches,
                    "different active users",
                )
            for g in GPUS:
                r = next(memory)
                require(
                    (
                        int(r["block"]),
                        int(r["gpu"]),
                        int(r["base_bytes"]),
                        int(r["peak_bytes"]),
                        int(r["limit"]),
                    )
                    == (b, g, base[g], peak[g], BUDGET[g])
                    and int(r["free_before"]) >= BUDGET[g] + GUARD,
                    ("physical limits", b, g),
                )
            summary.append(replay(rows, ticks, b, trial, batches, sessions))
            users.extend(sessions)
        for raw in (rows, ticks, memory, decisions):
            require(next(raw, None) is None, "extra measurements")
    verify_records(folder, FILES, summary, users, save)
    return summary, users


def describe(summary, users, folder):
    results = {(r["seed"], r["mode"]): r for r in summary}
    ticks = read(folder / "ticks.csv")
    print(
        "trials, frames, late",
        len(summary),
        sum(r["frames"] for r in summary),
        sum(r["late"] for r in summary),
    )
    print(
        "mode admitted rejected passed_users frames late passed_runs worst_late max_streak",
        "all_demand_pct median_p99_ms max_ms median_admission_p99_ms max_admission_ms",
    )
    for mode in MODES:
        rows = [results[s, mode] for s in SEEDS]
        print(
            mode,
            *(
                sum(r[key] for r in rows)
                for key in ("admitted", "rejected", "passed_users", "frames", "late")
            ),
            sum(not r["late"] for r in rows),
            max(r["worst_late"] for r in rows),
            max(r["max_streak"] for r in rows),
            round(
                sum(r["on_time"] for r in rows) * 100 / (len(SEEDS) * COUNT * LIFETIME),
                6,
            ),
            median(r["p99_ms"] for r in rows),
            max(r["max_ms"] for r in rows),
            median(r["admission_p99_ms"] for r in rows),
            max(r["admission_max_ms"] for r in rows),
        )
        print("reasons", Counter(u["reason"] for u in users if u["mode"] == mode))
        print("late frames by seed", [r["late"] for r in rows])
        gate = [
            t
            for t in ticks
            if summary[int(t["block"])]["mode"] == mode
            and float(t["ready_ms"]) > PERIOD
        ]
        print(
            "ticks already late before routing, frames, ticks with admission over budget",
            len(gate),
            sum(int(t["active"]) for t in gate),
            sum(float(t["ready_ms"]) - float(t["entry_ms"]) > PERIOD for t in gate),
        )
        print(
            "runs where p99 met the deadline but a user missed it",
            sum(r["p99_ms"] <= PERIOD and r["late"] > 0 for r in rows),
        )
    for base, pool in (("warm", "pool17"), ("warm16", "pool16")):
        for key in (
            "on_time",
            "admitted",
            "passed_users",
            "late",
            "p99_ms",
            "admission_p99_ms",
        ):
            values = [results[s, pool][key] - results[s, base][key] for s in SEEDS]
            if key == "on_time":
                print(
                    pool,
                    "minus",
                    base,
                    "on_time_pp",
                    paired(
                        [v * 100 / (COUNT * LIFETIME) for v in values],
                        lambda x: sum(x) / len(x),
                    ),
                )
            else:
                print(pool, "minus", base, key, paired(values))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=DATA / "stream-replay")
    cli.add_argument(
        "--save", action="store_true", help="write new summary and checksums"
    )
    args = cli.parse_args()
    describe(*verify(args.folder, args.save), args.folder)
