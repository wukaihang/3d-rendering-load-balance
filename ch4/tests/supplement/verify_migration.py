"""Verify the copy and ownership timeline, then replay each logical user once."""

import argparse
import csv
import gzip
import io
import json
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "supplement"))

import migration as m
import verify_study as v
from replay import BUDGET, check, d, gpu_frames, late_stats, percentile, rounded


def manifest(folder, allow_pilot):
    config = json.loads((folder / "config.json").read_text())
    check(not config["pilot"] or allow_pilot, "pilot excluded")
    expected = m.protocol(config["pilot"])
    check(all(config[k] == val for k, val in expected.items()), "migration design")
    check(len(config["binary"]) == 64 and len(config["cards"]) == 4, "hardware")
    placed = m.copies(m.roster())
    v.same_csv(folder / "sessions.csv", placed)
    v.same_csv(folder / "prices.csv", d.price_rows("migration"))
    limits = v.check_inventory(folder, placed)
    idle = d.read(folder / "2.probe.csv")
    check(len(idle) == 6, "idle transfer count")
    for j, r in enumerate(idle):
        check(int(r["trial"]) == j and int(r["bytes"]) == m.BYTES, "idle bytes")
        parts = [float(r[k + "_ms"]) for k in ("allocate", "upload", "check")]
        check(
            min(parts) > 0 and abs(sum(parts) - float(r["ready_ms"])) < 3e-6,
            "idle transfer duration",
        )
    blocks = d.read(folder / "blocks.csv")
    jobs = list(m.jobs(config))
    for b, (job, row) in enumerate(zip(jobs, blocks, strict=True)):
        check(all(row[k] == str(val) for k, val in m.block_row(b, job).items()), "plan")
        check(all(0 < int(row[f"gpu{g}"]) < limits[g] for g in d.GPUS), "memory")
        check(
            len(row["sha256"]) == 64 and int(row["t0_ns"]) > 0, "missing run metadata"
        )
    return [(job, row, limits) for job, row in zip(jobs, blocks, strict=True)]


def events_for(z, block, gpu):
    ticks = csv.DictReader(io.StringIO(z.read(f"{gpu}.ticks.csv").decode()))
    lag = [float(t["lag_ms"]) for t in ticks]
    events = csv.DictReader(io.StringIO(z.read(f"{gpu}.events.csv").decode()))
    for r in events:
        t = int(r["tick"])
        if t >= 0:
            check(
                float(r["end_ms"]) <= t * BUDGET + lag[t] + 2e-6, "event after decision"
            )
        yield {"block": block, "gpu": gpu, **r}


def timeline(block, job, events, limits):
    """Derive the only valid event sequence from pulse length and publication time."""
    logs = [[] for _ in d.GPUS]
    last = [0.0] * 4
    for e in events:
        g, t = int(e["gpu"]), int(e["tick"])
        a, b = float(e["begin_ms"]), float(e["end_ms"])
        check(int(e["block"]) == block and g in (m.SOURCE, m.TARGET), "event owner")
        check(0 < int(e["memory"]) < limits[g], "transfer memory")
        check(
            last[g] <= a <= b and math.isfinite(b) and a + 2e-6 >= t * BUDGET,
            "event time",
        )
        last[g] = b
        logs[g].append(e)
    source, target = logs[m.SOURCE], logs[m.TARGET]

    def take(log, tick, name, size=0, handoff=-1):
        check(log, f"missing {name}")
        e = log.pop(0)
        check(
            (int(e["tick"]), e["event"], int(e["bytes"]), int(e["handoff"]))
            == (tick, name, size, handoff),
            (block, name, e),
        )
        return float(e["begin_ms"]), float(e["end_ms"])

    ready = job.transfer == "ready"
    for log, present in [(source, not ready), (target, ready)]:
        check(
            take(
                log,
                -1,
                "initial",
                m.BYTES if present else 0,
                m.ARRIVAL if ready else -1,
            )
            == (0, 0),
            "initial geometry",
        )
    switch = m.ARRIVAL if ready else job.stop
    copied = 0
    upload = 0.0
    publish = release = acquire = None
    if job.transfer in ("bulk", "paced"):
        take(target, m.ARRIVAL, "reserve", m.BYTES)
        for t in range(m.ARRIVAL, job.stop):
            size = m.BYTES if job.transfer == "bulk" else min(m.CHUNK, m.BYTES - copied)
            a, b = take(target, t, "upload", size)
            upload += b - a
            copied += size
            if copied == m.BYTES:
                take(target, t, "validate")
                check(target, "missing publication")
                now = float(target[0]["begin_ms"])
                next_view = m.ARRIVAL + d.LENGTH * (
                    1 + int((now / BUDGET + 1 - m.ARRIVAL) / d.LENGTH)
                )
                _, publish = take(target, t, "publish", handoff=next_view)
                switch = min(next_view, job.stop)
                break
        if switch == job.stop:
            take(target, job.stop, "discard", copied)
        else:
            drain, _ = take(source, switch, "drain", handoff=switch)
            _, release = take(source, switch, "release", m.BYTES)
            _, acquire = take(target, switch, "acquire")
            check(publish <= drain <= acquire, "unsafe handoff")
    check(not source and not target, "unexpected migration event")

    def since(t):
        return "" if t is None else round(t - m.ARRIVAL * BUDGET, 6)

    return {
        "moved_frames": (job.stop - switch) * m.GROUP,
        "transferred_bytes": copied,
        "upload_ms": round(upload, 6),
        "publish_ms": since(publish),
        "switch_tick": switch if switch < job.stop else "",
        "acquire_ms": since(acquire),
        "release_ms": since(release),
    }


def schedule_for(sessions, job, gpu, switch):
    schedule = m.visits(sessions, job)
    for s in sessions:
        if s["model"] or s["gpu"] != m.SOURCE:
            continue
        sid = s["session"]
        if gpu == m.TARGET:
            schedule[sid] = d.Visit((switch - m.ARRIVAL) % d.FRAMES, switch, job.stop)
        else:
            schedule[sid] = d.Visit(0, m.ARRIVAL, switch)
    return schedule


def summarize(args):
    folder, job, row, limits = args
    block = int(row["block"])
    path = folder / f"{block:04d}.zip"
    check(d.digest(path) == row["sha256"], path)
    sessions = m.roster()
    trial = d.Trial(job.seed, "sync75", len(sessions))
    visits = m.visits(sessions, job)
    delays = [[] for _ in sessions]
    services = [0.0] * len(sessions)
    builds = [0] * len(sessions)
    restarts = 0
    busy = [0.0] * 4
    with ZipFile(path) as z:
        check(len(z.namelist()) == 12, "file count")
        events = [e for g in d.GPUS for e in events_for(z, block, g)]
        movement = timeline(block, job, events, limits)
        switch = movement["switch_tick"] or job.stop
        for g in d.GPUS:
            schedule = schedule_for(sessions, job, g, switch)
            cursor = [s.start for s in schedule]
            frames = gpu_frames(
                z,
                trial,
                g,
                m.copies(sessions),
                schedule,
                [d.LENGTH] * 12,
                d.parameters("migration"),
                job.steps,
            )
            for sid, edit, age, end, ms, _, build, _ in frames:
                t = cursor[sid]
                cursor[sid] += 1
                v0 = visits[sid]
                check(
                    t == v0.start + len(delays[sid])
                    and edit == (t - v0.start + v0.shift) % d.FRAMES,
                    "missing, repeated or out-of-phase frame",
                )
                if delays[sid]:
                    check(
                        delays[sid][-1] <= BUDGET + end - ms + 2e-6,
                        "logical user overlap",
                    )
                if g == m.TARGET and t == switch and not sessions[sid]["model"]:
                    check(age == 0, "target inherited private state")
                    restarts += 1
                builds[sid] += int(build)
                delays[sid].append(end)
                services[sid] += ms
                busy[g] += ms
    check(restarts == (m.GROUP if switch < job.stop else 0), "incorrect arrivals")
    users = []
    for sid, samples in enumerate(delays):
        hot = not sessions[sid]["model"]
        late, streak = late_stats(samples)
        users.append(
            rounded(
                {
                    "block": block,
                    "session": sid,
                    "hot": int(hot),
                    "frames": len(samples),
                    "late": late,
                    "max_streak": streak,
                    "pre_late": 0
                    if hot
                    else sum(x > BUDGET for x in samples[: m.ARRIVAL]),
                    "tail_late": 0
                    if hot
                    else sum(x > BUDGET for x in samples[job.stop :]),
                    "builds": builds[sid],
                    "service_ms": services[sid],
                    "response_ms": sum(samples),
                    "p99_ms": percentile(samples, 0.99),
                    "max_ms": max(samples),
                }
            )
        )
    all_values = [x for samples in delays for x in samples]
    metrics = rounded(
        {
            **m.block_row(block, job),
            **movement,
            **counts(users),
            "mean_ms": statistics.mean(all_values),
            "p99_ms": percentile(all_values, 0.99),
            "max_ms": max(all_values),
            "service_ms": sum(busy),
            "max_worker_ms": max(busy),
            "busy_cv": statistics.pstdev(busy) / statistics.mean(busy),
            **{f"gpu{g}_ms": busy[g] for g in d.GPUS},
        }
    )
    return metrics, users, events


def counts(users):
    def total(k, hot=None):
        return sum(int(u[k]) for u in users if hot is None or int(u["hot"]) == hot)

    return {
        "frames": total("frames"),
        "late": total("late"),
        "pre_late": total("pre_late"),
        "background_late": total("late", 0) - total("pre_late") - total("tail_late"),
        "hot_late": total("late", 1),
        "tail_late": total("tail_late"),
        "worst_late": max(int(u["late"]) for u in users),
        "max_streak": max(int(u["max_streak"]) for u in users),
        "users_over_1pct": sum(int(u["late"]) * 100 > int(u["frames"]) for u in users),
        "builds": total("builds"),
    }


def validate(job, row, limits, summary, users, events):
    b = int(row["block"])
    for s, u in zip(m.roster(), users, strict=True):
        hot = int(s["model"] == 0)
        n = job.duration if hot else job.steps
        check(
            (int(u["block"]), int(u["session"]), int(u["hot"]), int(u["frames"]))
            == (b, s["session"], hot, n),
            "user binding",
        )
        check(
            0 <= int(u["max_streak"]) <= int(u["late"]) <= n
            and 0 <= int(u["builds"]) <= n,
            "counts",
        )
        pre, tail = int(u["pre_late"]), int(u["tail_late"])
        check(
            0 <= pre <= (1 - hot) * m.ARRIVAL
            and 0 <= tail <= (1 - hot) * m.TAIL
            and 0 <= int(u["late"]) - pre - tail <= job.duration,
            "phase counts",
        )
        check(
            0 < float(u["p99_ms"]) <= float(u["max_ms"])
            and 0 < float(u["service_ms"]) <= float(u["response_ms"]),
            "latency",
        )
    expected = {
        **m.block_row(b, job),
        **timeline(b, job, events, limits),
        **counts(users),
    }
    check(
        all(str(summary[k]) == str(val) for k, val in expected.items()),
        "migration totals",
    )
    busy = [float(summary[f"gpu{g}_ms"]) for g in d.GPUS]
    check(
        min(busy) > 0
        and abs(sum(busy) - float(summary["service_ms"])) < 3e-6
        and max(busy) == float(summary["max_worker_ms"])
        and abs(
            statistics.pstdev(busy) / statistics.mean(busy) - float(summary["busy_cv"])
        )
        < 1e-6,
        "device totals",
    )
    check(
        abs(sum(busy) - sum(float(u["service_ms"]) for u in users)) < len(users) * 1e-6
        and abs(
            sum(float(u["response_ms"]) for u in users) / expected["frames"]
            - float(summary["mean_ms"])
        )
        < 1e-6,
        "user totals",
    )
    check(
        0
        < float(summary["p99_ms"])
        <= float(summary["max_ms"])
        == max(float(u["max_ms"]) for u in users),
        "response percentiles",
    )


def compact(folder):
    def groups(name):
        for _, rows in groupby(d.read(folder / name), lambda r: r["block"]):
            yield list(rows)

    jobs = manifest(folder, False)
    summaries = d.read(folder / "summary.csv")
    for job, s, users, events in zip(
        jobs, summaries, groups("users.csv.gz"), groups("events.csv.gz"), strict=True
    ):
        validate(*job, s, users, events)
    return summaries


def replay(folder, workers, export):
    jobs = manifest(folder, not export)
    summaries, all_users, all_events = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(summarize, [(folder, *job) for job in jobs])
        for job, (summary, users, events) in zip(jobs, results, strict=True):
            validate(*job, summary, users, events)
            summaries.append(summary)
            all_users.extend(users)
            all_events.extend(events)
    v.store(folder / "summary.csv", v.csv_bytes(summaries))
    for name, rows in [("users", all_users), ("events", all_events)]:
        v.store(
            folder / f"{name}.csv.gz",
            gzip.compress(v.csv_bytes(rows), compresslevel=6, mtime=0),
        )
    if export:
        target = d.RESULTS / "migration"
        files = [
            *v.BASIC,
            "2.probe.csv",
            "summary.csv",
            "users.csv.gz",
            "events.csv.gz",
        ]
        v.archive(folder, target, files)
        v.check_hashes(target)
        compact(target)
    return summaries


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--compact", action="store_true")
    args = cli.parse_args()
    if args.compact:
        v.check_hashes(args.folder)
        results = compact(args.folder)
    else:
        results = replay(args.folder, args.workers, args.export)
    print(
        args.folder,
        "verified blocks",
        len(results),
        "frames",
        sum(int(r["frames"]) for r in results),
        "late",
        sum(int(r["late"]) for r in results),
    )
