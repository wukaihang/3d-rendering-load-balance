"""Rebuild per-session and timing statistics independently from archived GPU logs."""

import argparse
import csv
import gzip
import io
import json
import math
import shutil
import statistics
import sys
from collections import defaultdict
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import Path as ZipPath
from zipfile import ZipFile

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src" / "model-library-31")
)

from experiment import BUDGET, GPUS, HERE, LENGTH, check, digest, read
from experiment_sessions import make_sessions
from rolling import (
    ABLATIONS,
    MARGIN,
    POLICIES,
    costs,
    layout,
    methods,
    phases,
    plans,
    sources,
)
from verify_sessions import percentile
from versions import verify_drivers


def margin_for(policy):
    return 0.0 if policy in ("no_margin", "no_feedback_no_margin") else MARGIN


def request_price(coeff):
    return sum(
        (b + (LENGTH - 1) * u)
        for (model, method), (b, u) in coeff.items()
        if method == 0
    ) / (31 * LENGTH)


def check_controls(config, coeff):
    policies = config["policies"]
    check(config["margin"] == MARGIN, "changed default margin")
    check(all(p in POLICIES + ABLATIONS for p in policies), "unexpected policy")
    expected = (
        {p: margin_for(p) for p in policies} if set(policies) & set(ABLATIONS) else None
    )
    check(config.get("margins_ms") == expected, "changed policy margins")
    if "count" in policies:
        check(abs(config["request_ms"] - request_price(coeff)) < 1e-12, "request price")


def choose(jobs, model_costs, ages, resident, lag, scale, policy, selected, unit=None):
    """Reconstruct decisions without consulting actual times of pending jobs."""
    dynamic = policy in ("rolling", "immediate") + ABLATIONS

    def price(first, other, age):
        if policy == "count":
            return unit
        if policy == "mean":
            return (first + (LENGTH - 1) * other) / LENGTH
        return other if age else first

    choices = {}
    prices = {}
    offers = []
    for sid in jobs:
        start, update = model_costs[sid // 2, 0]
        build, query = model_costs[sid // 2, 1]
        age = ages[sid]
        table = sid in resident if dynamic else bool(selected[sid])
        choices[sid] = table
        if table:
            prices[sid] = price(build, query, age)
            continue
        prices[sid] = price(start, update, age)
        if not dynamic or (age and policy == "immediate"):
            continue
        extra = build - (update if age else start)
        gain = (LENGTH - 1 - age) * (update - query) - extra
        if gain > 0:
            priority = -gain / extra if extra > 0 else -math.inf
            offers.append((priority, sid, extra, price(build, query, 0)))
    load = sum(prices.values())
    for _, sid, extra, build in sorted(offers):
        revised = load + (build - prices[sid])
        if extra <= 0 or lag + scale * revised <= BUDGET - margin_for(policy):
            load = revised
            choices[sid] = True
            prices[sid] = build
    return {sid for sid in jobs if choices[sid]}, sum(prices.values())


def replay_gpu(archive, gpu, jobs, coeff, shifts, selected, policy, seed, steps):
    tick_rows = list(
        csv.DictReader(io.StringIO(archive.read(f"{gpu}.ticks.csv").decode()))
    )
    check(len(tick_rows) == steps, "wrong tick count")
    frame_log = io.StringIO(archive.read(f"{gpu}.frames.csv").decode())
    rows = csv.reader(frame_log)
    check(
        next(rows)
        == ["tick", "session", "input", "table", "build", "start_ms", "end_ms"],
        "frame header",
    )
    ages = {sid: -1 for sid in jobs}
    resident = set()
    previous_end = 0.0
    scale = 1.0
    unit = request_price(coeff) if policy == "count" else None
    for tick in range(-LENGTH, steps):
        lag = 0.0
        if tick >= 0:
            sample = tick_rows[tick]
            lag = float(sample["lag_ms"])
            check(
                0 <= lag and abs(scale - float(sample["scale"])) < 1e-8,
                "timing feedback",
            )
        for sid in jobs:
            if (tick + shifts[sid]) % LENGTH == 0:
                ages[sid] = 0
                resident.discard(sid)
            else:
                ages[sid] += 1
        current, expected = choose(
            jobs, coeff, ages, resident, lag, scale, policy, selected, unit
        )
        if tick < 0:
            resident = current
            continue
        decision = float(sample["decision_ms"])
        check(
            decision >= 0 and abs(expected - float(sample["estimated_ms"])) < 1e-7,
            "estimate",
        )
        service = 0.0
        for pos in range(len(jobs)):
            sid = jobs[(pos + tick + seed % 62) % len(jobs)]
            frame = (tick + shifts[sid]) % 180
            table = sid in current
            build = table and sid not in resident
            row = next(rows)
            check(
                list(map(int, row[:5])) == [tick, sid, frame, int(table), int(build)],
                ("request or decision mismatch", gpu, tick, sid, row),
            )
            start, end = map(float, row[5:])
            check(
                math.isfinite(end) and lag + decision <= start + 1e-6 and start <= end,
                "frame time",
            )
            check(start + tick * BUDGET + 2e-6 >= previous_end, "overlapping GPU work")
            previous_end = end + tick * BUDGET
            service += end - start
            yield (
                sid,
                end,
                frame % LENGTH,
                table,
                build,
                end - start,
                decision if pos == 0 else None,
            )
        measured = float(sample["service_ms"])
        check(abs(service - measured) < 0.00005, "service time")
        if policy in ("rolling", "immediate", "mean", "count", "no_margin"):
            scale += (min(2, max(1, measured / expected)) - scale) / 8
        resident = current
    check(next(rows, None) is None, "extra output")


def summarize(folder, row, steps, jobs, sessions, coeff, include_mean=False):
    seed = int(row["seed"])
    shifts = phases(seed, row["mode"], len(sessions))
    selected = methods(row["policy"], sessions, coeff, shifts)
    path = folder / f"{int(row['block']):04d}.zip"
    check(digest(path) == row["sha256"], path)
    delays = [[] for _ in sessions]
    starts, updates, decisions = [], [], []
    busy = [0.0] * len(GPUS)
    tables = builds = deferred = 0
    with path.open("rb") as stream, ZipFile(stream) as archive:
        check(len(archive.namelist()) == 8, "missing or extra GPU log")
        for gpu in GPUS:
            records = replay_gpu(
                archive,
                gpu,
                jobs[gpu],
                coeff,
                shifts,
                selected,
                row["policy"],
                seed,
                steps,
            )
            for sid, end, age, table, build, service, decision in records:
                delays[sid].append(end)
                (updates if age else starts).append(end)
                if decision is not None:
                    decisions.append(decision)
                busy[gpu] += service
                tables += int(table)
                builds += int(build)
                deferred += int(build and age > 0)
    users = []
    for sid, values in enumerate(delays):
        check(len(values) == steps, ("missing session frames", sid))
        groups = groupby(t > BUDGET for t in values)
        runs = [sum(1 for _ in group) for late, group in groups if late]
        users.append(
            [
                row["block"],
                sid,
                sum(runs),
                max(runs, default=0),
                round(percentile(values, 0.99), 6),
            ]
        )
    complete = starts + updates
    summary = {k: row[k] for k in ("block", "seed", "mode", "policy")}
    summary.update(
        frames=len(complete),
        late=sum(u[2] for u in users),
        worst_late=max(u[2] for u in users),
        max_streak=max(u[3] for u in users),
        users_over_1pct=sum(u[2] * 100 > steps for u in users),
        p95_ms=percentile(complete, 0.95),
        p99_ms=percentile(complete, 0.99),
        start_p99_ms=percentile(starts, 0.99),
        update_p99_ms=percentile(updates, 0.99),
        max_ms=max(complete),
        service_ms=sum(busy),
        max_worker_ms=max(busy),
        busy_cv=statistics.pstdev(busy) / statistics.mean(busy),
        decision_p99_ms=percentile(decisions, 0.99),
        table_frames=tables,
        builds=builds,
        deferred=deferred,
    )
    if include_mean:
        summary["mean_ms"] = statistics.mean(complete)
    return {
        k: round(v, 6) if isinstance(v, float) else v for k, v in summary.items()
    }, users


def verify(folder, partial=False):
    config = json.loads((folder / "config.json").read_text())
    verify_drivers(config["sources"], sources())
    items = read(HERE / "models.csv")
    coeff = costs(items)
    check_controls(config, coeff)
    mapping = layout(items, coeff, config["layout"])
    check(
        len(items) == 31 and all(len(set(cards)) == 2 for cards in mapping.values()),
        "replicas",
    )
    sessions = make_sessions(items, mapping)
    check(
        read(folder / "sessions.csv")
        == [{k: str(v) for k, v in s.items()} for s in sessions],
        "placement",
    )
    jobs = [[s["session"] for s in sessions if s["gpu"] == g] for g in GPUS]
    limits = []
    for g in GPUS:
        inventory = read(folder / f"{g}.inventory.csv")
        for sid, rec in zip(jobs[g], inventory, strict=True):
            check(
                int(rec["session"]) == sid and rec["model"] == items[sid // 2]["model"],
                "inventory",
            )
            check(
                int(rec["checked_frames"]) == 180 * (LENGTH + 1)
                and int(rec["errors"]) == 0,
                "pixel check",
            )
        limits.append(int(inventory[0]["capacity"]))
    expected = list(plans(config))
    blocks = read(folder / "blocks.csv")
    check(blocks and (partial or len(blocks) == len(expected)), "incomplete run")
    summaries, users = [], []
    packed = folder / "blocks.zip"
    with ZipFile(packed) if packed.is_file() else nullcontext() as bundle:
        logs = folder
        if bundle is not None:
            check(
                bundle.namelist() == [f"{i:04d}.zip" for i in range(len(blocks))],
                "missing, duplicate or out-of-order archive",
            )
            logs = ZipPath(bundle)
        for block, row in enumerate(blocks):
            check(
                int(row["block"]) == block
                and expected[block] == (int(row["seed"]), row["mode"], row["policy"]),
                "block order",
            )
            check(all(0 < int(row[f"gpu{g}"]) < limits[g] for g in GPUS), "memory")
            # The original one-method confirmation predates mean-response reporting.
            summary, session_rows = summarize(
                logs,
                row,
                config["steps"],
                jobs,
                sessions,
                coeff,
                include_mean=config["steps"] == 3600 and len(config["policies"]) > 1,
            )
            summaries.append(summary)
            users.extend(session_rows)
    return summaries, users


def interrupted_group(part, config, rows, keep, expected):
    """Keep first-attempt outcomes from an interrupted, subsequently repeated seed."""
    items = read(HERE / "models.csv")
    coeff = costs(items)
    sessions = make_sessions(items, layout(items, coeff, config["layout"]))
    jobs = [[s["session"] for s in sessions if s["gpu"] == g] for g in GPUS]
    for i in range(keep, len(rows) + 1):
        seed, mode, policy = expected[i]
        recorded = i < len(rows)
        late, over, sha = "", "", ""
        if recorded:
            result, _ = summarize(part, rows[i], config["steps"], jobs, sessions, coeff)
            late, over, sha = (
                result["late"],
                result["users_over_1pct"],
                rows[i]["sha256"],
            )
        yield {
            "source_run": part.name,
            "source_block": i,
            "seed": seed,
            "mode": mode,
            "policy": policy,
            "status": "complete" if recorded else "incomplete",
            "late": late,
            "users_over_1pct": over,
            "sha256": sha,
            "source_index": digest(part / "blocks.csv"),
        }


def join_runs(destination, parts):
    """Keep the original plan and the complete prefix of each interrupted run."""
    check(not destination.exists(), f"output exists: {destination}")
    original = json.loads((parts[0] / "config.json").read_text())
    per_seed = len(original["modes"]) * len(original["policies"])
    check(per_seed > 0, "missing experimental conditions")
    stop = original["first_seed"] + original["seeds"]
    common = ["sessions.csv", *(f"{g}.inventory.csv" for g in GPUS)]
    merged = []
    attempts = []
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "merged"
        stage.mkdir()
        for name in ["config.json", *common]:
            shutil.copyfile(parts[0] / name, stage / name)
        for part in parts:
            config = json.loads((part / "config.json").read_text())
            first = original["first_seed"] + len(merged) // per_seed
            check(
                config == {**original, "first_seed": first, "seeds": stop - first},
                f"unexpected continuation: {part}",
            )
            for name in common:
                check(digest(part / name) == digest(stage / name), (part, name))
            rows = read(part / "blocks.csv")
            expected = list(plans(config))
            check(0 < len(rows) <= len(expected), f"invalid run length: {part}")
            # A partial seed remains in its source directory; the next part
            # must start by rerunning that seed with all paired policies.
            keep = len(rows) // per_seed * per_seed
            for i, row in enumerate(rows):
                check(
                    int(row["block"]) == i
                    and (int(row["seed"]), row["mode"], row["policy"]) == expected[i],
                    (part, "unexpected seed order"),
                )
                block = len(merged)
                archive = part / f"{i:04d}.zip"
                check(digest(archive) == row["sha256"], archive)
                if i >= keep:
                    continue
                shutil.copyfile(archive, stage / f"{block:04d}.zip")
                merged.append(
                    {**row, "block": block, "source_run": part.name, "source_block": i}
                )
            if per_seed > 1 and len(rows) < len(expected):
                attempts.extend(interrupted_group(part, config, rows, keep, expected))
        check(len(merged) == original["seeds"] * per_seed, "incomplete seed list")
        if attempts:
            with (stage / "attempts.csv").open("x") as f:
                writer = csv.DictWriter(f, fieldnames=attempts[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(attempts)
        with (stage / "blocks.csv").open("x") as f:
            writer = csv.DictWriter(f, fieldnames=merged[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(merged)
        check(not destination.exists(), destination)
        stage.rename(destination)


def overview(summaries):
    groups = defaultdict(list)
    for row in summaries:
        groups[row["mode"], row["policy"]].append(row)
    print(
        "mode policy runs failures late_total worst_user_late median_p99_ms service_ms table_pct deferred"
    )
    for (mode, policy), rows in sorted(groups.items()):
        print(
            mode,
            policy,
            len(rows),
            sum(r["users_over_1pct"] > 0 for r in rows),
            sum(r["late"] for r in rows),
            max(r["worst_late"] for r in rows),
            round(statistics.median(r["p99_ms"] for r in rows), 3),
            round(statistics.median(r["service_ms"] for r in rows), 2),
            round(
                statistics.median(100 * r["table_frames"] / r["frames"] for r in rows),
                2,
            ),
            sum(r["deferred"] for r in rows),
        )


def save_or_check(path, header, rows):
    result = io.StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    compressed = path.with_suffix(path.suffix + ".gz")
    if compressed.exists():
        check(
            gzip.decompress(compressed.read_bytes()) == result.getvalue().encode(),
            f"recomputed summary differs: {compressed}",
        )
    if path.exists():
        check(
            path.read_text() == result.getvalue(), f"recomputed summary differs: {path}"
        )
    elif not compressed.exists():
        with path.open("x") as stream:
            stream.write(result.getvalue())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--partial", action="store_true", help="inspect completed blocks without saving"
    )
    group.add_argument(
        "--parts",
        nargs="+",
        type=Path,
        help="join a run and its continuations in a new folder",
    )
    args = cli.parse_args()
    if args.parts:
        join_runs(args.folder, args.parts)
    results, users = verify(args.folder, args.partial)
    overview(results)
    if not args.partial:
        save_or_check(
            args.folder / "summary.csv",
            results[0].keys(),
            (r.values() for r in results),
        )
        save_or_check(
            args.folder / "users.csv",
            ["block", "session", "late", "max_streak", "p99_ms"],
            users,
        )
