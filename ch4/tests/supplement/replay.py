"""Independent, frame-by-frame checks of phase, residency, budget and render order."""

import csv
import io
import math
import statistics
import sys
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

CH4 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CH4 / "src" / "supplement"))
sys.path.insert(0, str(CH4 / "tests" / "model-library-31"))

import design as d
from experiment import BUDGET, check, digest
from verify_sessions import percentile


def choose(trial, cost, active, age, resident, lag, scale):
    """Price all existing service before ordering optional builds."""
    decisions = {}
    offers = []
    for sid in active:
        begin, update, build, query = cost[sid]
        if sid in resident:
            decisions[sid] = query
            continue
        base = update if age[sid] else begin
        decisions[sid] = base
        if trial.policy == "key" or (trial.policy == "immediate" and age[sid]):
            continue
        extra = build - base
        gain = max(0, d.LENGTH - age[sid] - 1) * (update - query) - extra
        if gain > 0:
            priority = -gain / extra if extra > 0 else -math.inf
            offers.append((priority, sid, extra, build))
    chosen = set(resident)
    total = sum(decisions.values())
    for _, sid, extra, price in sorted(offers):
        revised = total + extra
        if extra <= 0 or lag + scale * revised <= BUDGET - trial.margin:
            total = revised
            chosen.add(sid)
            decisions[sid] = price
    return chosen, sum(decisions.values())


def record_reader(archive, gpu, kind, expected):
    stream = io.StringIO(archive.read(f"{gpu}.{kind}.csv").decode("ascii"))
    reader = csv.reader(stream)
    check(next(reader) == expected.split(","), f"unexpected {kind} log header")
    return reader


def gpu_frames(archive, trial, gpu, sessions, schedule, segments, prices, steps):
    """Yield (user, edit, age, response, service, table, build, decision) in execution order."""
    frames = record_reader(
        archive, gpu, "frames", "tick,session,input,table,build,start_ms,end_ms"
    )
    ticks = record_reader(
        archive, gpu, "ticks", "lag_ms,decision_ms,scale,estimated_ms,service_ms"
    )
    costs = {
        s["session"]: prices[trial.profile, s["model"]]
        for s in sessions
        if s["gpu"] == gpu and s["session"] < trial.users
    }
    orientations = d.views(segments)
    warmup = max(segments)
    resident = set()
    age = {}
    prev_end = 0.0
    scale = 1.0
    for t in range(-warmup, steps):
        lag = 0
        if t >= 0:
            lag, decision, factor, predicted, actual = map(float, next(ticks))
            check(
                lag >= 0 and decision >= 0 and abs(factor - scale) < 1e-10,
                f"feedback on GPU {gpu} tick {t}",
            )
        active = []
        indices = {}
        for sid in costs:
            v = schedule[sid]
            if v.start and t < v.start or t >= v.stop:
                continue
            active.append(sid)
            idx = (t + v.shift - v.start) % d.FRAMES
            indices[sid] = idx + d.FRAMES * orientations[idx]
            if sid not in age or orientations[idx] != orientations[idx - 1]:
                age[sid] = 0
                resident.discard(sid)
            else:
                age[sid] += 1
        resident.intersection_update(active)
        current, expected = choose(trial, costs, active, age, resident, lag, scale)
        if t < 0:
            resident = current
            continue
        check(abs(predicted - expected) < 1e-8, f"price on GPU {gpu} tick {t}")
        measured = 0.0
        for slot in range(len(active)):
            sid = active[(t + slot + trial.seed % trial.users) % len(active)]
            table = sid in current
            build = table and sid not in resident
            line = next(frames)
            check(
                list(map(int, line[:5]))
                == [t, sid, indices[sid], int(table), int(build)],
                ("frame order, view or method", gpu, t, sid, line),
            )
            start, end = map(float, line[5:])
            check(
                math.isfinite(end) and lag + decision <= start + 1e-6 and start <= end,
                ("bad timestamps", gpu, t, sid),
            )
            check(start + t * BUDGET + 2e-6 >= prev_end, ("overlap", gpu, t, sid))
            prev_end = end + t * BUDGET
            service = end - start
            measured += service
            yield (
                sid,
                indices[sid] % d.FRAMES,
                age[sid],
                end,
                service,
                table,
                build,
                decision if slot == 0 else None,
            )
        check(
            abs(measured - actual) <= len(active) * 1.01e-6, "inconsistent service time"
        )
        if trial.policy in ("rolling", "immediate"):
            factor = min(2, max(1, actual / expected))
            scale = (7 * scale + factor) / 8
        resident = current
    check(next(ticks, None) is None and next(frames, None) is None, "trailing frames")


def rounded(values):
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()}


def late_stats(delays):
    runs = [
        sum(1 for _ in group)
        for late, group in groupby(x > BUDGET for x in delays)
        if late
    ]
    return sum(runs), max(runs, default=0)


def payback(services, key, build_positions, offset, segments):
    """Count complete-view builds whose measured suffix cost did not beat all-key."""
    ends = {}
    t = 0
    for length in segments:
        ends[t] = length
        t += length
    complete = unpaid = 0
    for start, age in build_positions:
        first = start - age
        if first < 0:
            continue
        last = first + ends[(first + offset) % d.FRAMES]
        if last > len(services):
            continue
        complete += 1
        unpaid += sum(services[start:last]) >= sum(key[start:last])
    return complete, unpaid


def summarize(folder, config, sessions, trial, row, reference):
    block = int(row["block"])
    archive = folder / f"{block:04d}.zip"
    check(digest(archive) == row["sha256"], f"raw timing changed: {archive}")
    study = config["study"]
    prices = d.parameters(study)
    segments = d.lengths(trial)
    schedule = d.visits(config, trial)
    n = trial.users
    delays = [[] for _ in schedule]
    services = [[] for _ in schedule]
    builds = [[] for _ in schedule]
    table_count = [0] * n
    start_late = [0] * n
    profiles = ("source", "short", d.BASE) if study in d.FAMILIES else ()
    errors = [{p: 0.0 for p in profiles} for _ in schedule]
    busy = [0.0] * 4
    starts, updates, decisions = [], [], []
    with ZipFile(archive) as z:
        check(len(z.namelist()) == 8, "wrong file count")
        for gpu in d.GPUS:
            for sid, _, age, end, ms, table, build, decision in gpu_frames(
                z, trial, gpu, sessions, schedule, segments, prices, config["steps"]
            ):
                idx = len(delays[sid])
                if build:
                    builds[sid].append((idx, age))
                start_late[sid] += int(end > BUDGET and not age)
                table_count[sid] += int(table)
                if decision is not None:
                    decisions.append(decision)
                (updates if age else starts).append(end)
                delays[sid].append(end)
                services[sid].append(ms)
                busy[gpu] += ms
                # All estimates are also scored on exactly the same executed paths.
                kind = (2 if table else 0) + int(age > 0 and not build)
                for profile in profiles:
                    errors[sid][profile] += abs(
                        ms - prices[profile, sessions[sid]["model"]][kind]
                    )
    users = []
    for sid, values in enumerate(delays):
        v = schedule[sid]
        check(len(values) == v.stop - v.start, "incomplete user")
        late, streak = late_stats(values)
        complete = unpaid = 0
        if study == "duration" and trial.policy != "key":
            check(reference is not None, "missing matched key run")
            complete, unpaid = payback(
                services[sid], reference[sid], builds[sid], v.shift, segments
            )
        users.append(
            rounded(
                {
                    "block": block,
                    "session": sid,
                    "frames": len(values),
                    "late": late,
                    "max_streak": streak,
                    "start_late": start_late[sid],
                    "p99_ms": percentile(values, 0.99),
                    "max_ms": max(values),
                    "response_ms": sum(values),
                    "service_ms": sum(services[sid]),
                    "table_frames": table_count[sid],
                    "builds": len(builds[sid]),
                    "deferred": sum(a > 0 for _, a in builds[sid]),
                    "complete": complete,
                    "unpaid": unpaid,
                    **{p + "_abs_ms": x for p, x in errors[sid].items()},
                }
            )
        )
    all_values = starts + updates
    check(len(decisions) == config["steps"] * 4, "incomplete tick logs")
    result = rounded(
        {
            **{
                k: row[k]
                for k in (
                    "block",
                    "seed",
                    "mode",
                    "users",
                    "workload",
                    "policy",
                    "profile",
                    "margin",
                )
            },
            "frames": len(all_values),
            "starts": len(starts),
            "late": sum(u["late"] for u in users),
            "worst_late": max(u["late"] for u in users),
            "max_streak": max(u["max_streak"] for u in users),
            "users_over_1pct": sum(u["late"] * 100 > u["frames"] for u in users),
            "mean_ms": statistics.mean(all_values),
            "p95_ms": percentile(all_values, 0.95),
            "p99_ms": percentile(all_values, 0.99),
            "start_p99_ms": percentile(starts, 0.99),
            "update_p99_ms": percentile(updates, 0.99),
            "max_ms": max(all_values),
            "service_ms": sum(busy),
            "max_worker_ms": max(busy),
            "busy_cv": statistics.pstdev(busy) / statistics.mean(busy),
            "decision_p99_ms": percentile(decisions, 0.99),
            **{
                k: sum(u[k] for u in users)
                for k in (
                    "start_late",
                    "table_frames",
                    "builds",
                    "deferred",
                    "complete",
                    "unpaid",
                )
            },
        }
    )
    return result, users, services


def replay_group(args):
    folder, config, sessions, jobs = args
    output = []
    reference = None
    for trial, row in sorted(jobs, key=lambda pair: pair[0].policy != "key"):
        summary, users, service = summarize(
            folder, config, sessions, trial, row, reference
        )
        output.append((summary, users))
        if trial.policy == "key":
            reference = service
    return output
