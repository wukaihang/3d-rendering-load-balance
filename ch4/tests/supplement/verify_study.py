"""Recompute measured batches from ZIP files or verify portable Chapter 4 records."""

import argparse
import csv
import gzip
import io
import json
import math
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "supplement"))

from measure import block_row
from replay import check, d, digest, replay_group

BASIC = [
    "config.json",
    "sessions.csv",
    "prices.csv",
    "blocks.csv",
    *(f"{g}.inventory.csv" for g in d.GPUS),
]


def strings(row):
    return {k: str(v) for k, v in row.items()}


def same_csv(path, expected):
    check(d.read(path) == [strings(r) for r in expected], f"mismatch in {path}")


def check_configuration(folder, allow_pilot):
    config = json.loads((folder / "config.json").read_text())
    study = config["study"]
    selected = config["sizes"] if study in ("fine", "boundary", "capacity") else None
    plan = d.protocol(study, selected)
    if config.get("pilot"):
        check(allow_pilot, "pilot run excluded")
        plan.update(pilot=True, seeds=1, modes=["sync75"], first_seed=95001)
    check(all(config[k] == v for k, v in plan.items()), "changed protocol")
    check(config["sources"] == d.measurement_sources(), "changed measurement files")
    check(
        len(config["binary"]) == 64 and len(config["cards"]) == 4,
        "incomplete environment",
    )
    sessions = d.bindings(config)
    same_csv(folder / "sessions.csv", sessions)
    same_csv(folder / "prices.csv", d.price_rows(study))
    return config, sessions, check_inventory(folder, sessions)


def check_inventory(folder, sessions):
    capacities = []
    for g in d.GPUS:
        inventory = d.read(folder / f"{g}.inventory.csv")
        jobs = [s for s in sessions if s["gpu"] == g]
        capacities.append(int(inventory[0]["capacity"]))
        owners = {}
        for r, s in zip(inventory, jobs, strict=True):
            model, sid = s["model"], s["session"]
            owner = owners.setdefault(model, sid)
            check(
                int(r["session"]) == sid
                and int(r["owner"]) == owner
                and r["model"] == d.catalog()[model]["model"],
                "private state binding",
            )
            check(
                int(r["checked_frames"]) == 8 * d.FRAMES and int(r["errors"]) == 0,
                "pixel errors",
            )
            refs = int(r["reference_frames"])
            empty = int(r["empty_frames"])
            check(
                refs == 2 * d.FRAMES
                and 0 <= empty < refs
                and refs - empty
                <= int(r["foreground_pixels"])
                <= (refs - empty) * 1920 * 1080,
                f"foreground coverage {r['model']}",
            )
            check(
                int(r["capacity"]) == capacities[g]
                and 0 < int(r["ready_used"]) < capacities[g]
                and int(r["pool_records"]) > 0,
                "inventory memory",
            )
    return capacities


def manifest(folder, partial=False, allow_pilot=False):
    config, sessions, limits = check_configuration(folder, allow_pilot)
    rows = d.read(folder / "blocks.csv")
    trials = list(d.trials(config))
    check(
        0 < len(rows) <= len(trials) and (partial or len(rows) == len(trials)),
        "missing blocks",
    )
    for block, row in enumerate(rows):
        expected = block_row(config, block, trials[block])
        check(
            all(row[k] == str(v) for k, v in expected.items()), f"plan at block {block}"
        )
        check(all(0 < int(row[f"gpu{g}"]) < limits[g] for g in d.GPUS), "memory")
        check(
            len(row["sha256"]) == 64 and int(row["t0_ns"]) > 0,
            "timing origin or SHA-256",
        )
    return config, sessions, list(zip(trials, rows))


def verify_users(config, trial, block, summary, users):
    check(len(users) == trial.users, f"missing users at block {block}")
    schedule = d.visits(config, trial)
    for k in (
        "block",
        "seed",
        "mode",
        "workload",
        "users",
        "policy",
        "margin",
        "profile",
    ):
        expected = block if k == "block" else getattr(trial, k)
        check(str(summary[k]) == str(expected), f"unexpected {k} in summary")
    for sid, (u, v) in enumerate(zip(users, schedule, strict=True)):
        n = v.stop - v.start
        check(
            int(u["block"]) == block
            and int(u["session"]) == sid
            and int(u["frames"]) == n,
            "per-user timing index",
        )
        check(
            0 <= int(u["max_streak"]) <= int(u["late"]) <= n
            and 0 <= int(u["start_late"]) <= int(u["late"]),
            "late frames",
        )
        check(
            0 <= int(u["deferred"]) <= int(u["builds"]) <= int(u["table_frames"]) <= n,
            "table usage",
        )
        check(
            0 <= int(u["unpaid"]) <= int(u["complete"]) <= int(u["builds"]), "payback"
        )
        check(
            0 < float(u["p99_ms"]) <= float(u["max_ms"])
            and 0 < float(u["service_ms"]) <= float(u["response_ms"]),
            "invalid user response",
        )
        if trial.policy == "key":
            check(int(u["table_frames"]) == 0, "table use on single-key baseline")
        if trial.policy == "immediate":
            check(int(u["deferred"]) == 0, "late build on immediate baseline")
        if config["study"] in d.FAMILIES:
            for profile in ("source", "short", d.BASE):
                value = float(u[profile + "_abs_ms"])
                check(math.isfinite(value) and value >= 0, "invalid estimation error")
    for k in (
        "frames",
        "late",
        "start_late",
        "table_frames",
        "builds",
        "deferred",
        "complete",
        "unpaid",
    ):
        check(int(summary[k]) == sum(int(u[k]) for u in users), f"total {k}")
    check(
        int(summary["users_over_1pct"])
        == sum(int(r["late"]) * 100 > int(r["frames"]) for r in users),
        "individual criterion",
    )
    for k, measure in (
        ("worst_late", "late"),
        ("max_streak", "max_streak"),
        ("max_ms", "max_ms"),
    ):
        check(
            float(summary[k]) == max(float(r[measure]) for r in users), f"maximum {k}"
        )
    check(
        0
        < float(summary["p95_ms"])
        <= float(summary["p99_ms"])
        <= float(summary["max_ms"]),
        "invalid percentiles",
    )
    check(
        abs(
            sum(float(u["response_ms"]) for u in users) / int(summary["frames"])
            - float(summary["mean_ms"])
        )
        < 1.1e-6,
        "mean response",
    )
    busy = [0.0] * 4
    for s, u in zip(d.bindings(config), users):
        busy[s["gpu"]] += float(u["service_ms"])
    total = sum(busy)
    cv = math.sqrt(sum((x - total / 4) ** 2 for x in busy) / 4) / (total / 4)
    check(
        abs(total - float(summary["service_ms"])) < 1e-6 * len(users)
        and abs(max(busy) - float(summary["max_worker_ms"])) < 1e-6 * len(users)
        and abs(cv - float(summary["busy_cv"])) < 1.1e-6,
        "GPU service totals",
    )


def compact(folder):
    config, _, jobs = manifest(folder)
    summaries = d.read(folder / "summary.csv")
    grouped = groupby(d.read(folder / "users.csv.gz"), lambda r: int(r["block"]))
    for b, (job, summary, (index, users)) in enumerate(
        zip(jobs, summaries, grouped, strict=True)
    ):
        check(index == b, "block order")
        verify_users(config, job[0], b, summary, list(users))
    return summaries


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def store(path, data):
    if path.exists():
        check(path.read_bytes() == data, f"changed recomputation: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def checksums(folder, files):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in files)


def check_hashes(folder):
    entries = sorted(p.name for p in folder.iterdir() if p.name != "SHA256SUMS")
    check(
        (folder / "SHA256SUMS").read_text() == checksums(folder, entries),
        f"archive changed: {folder}",
    )


def archive(folder, target, files):
    """Populate an archive only after a complete replay. Existing archives are immutable."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "records"
        stage.mkdir()
        for name in files:
            shutil.copyfile(folder / name, stage / name)
        expected = checksums(stage, sorted(files))
        (stage / "SHA256SUMS").write_text(expected)
        if target.exists():
            check_hashes(target)
            check(
                expected == (target / "SHA256SUMS").read_text(),
                f"existing archive differs: {target}",
            )
        else:
            stage.rename(target)


def replay(folder, workers, partial=False, export=False):
    config, sessions, jobs = manifest(folder, partial, allow_pilot=not export)

    def pairing(job):
        trial, _ = job
        return trial.seed, trial.mode, trial.workload, trial.users

    groups = [list(g) for _, g in groupby(jobs, pairing)]
    if partial and config["study"] == "duration" and len(groups[-1]) != 3:
        groups.pop()
    work = [(folder, config, sessions, group) for group in groups]
    recomputed = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(replay_group, work):
            for summary, users in group:
                block = int(summary["block"])
                check(block not in recomputed, "repeated block")
                verify_users(config, jobs[block][0], block, summary, users)
                recomputed[block] = summary, users
    rows = [recomputed[b][0] for b in range(len(recomputed))]
    if not partial:
        check(len(rows) == len(jobs), "missing recomputed block")
        users = [u for b in range(len(rows)) for u in recomputed[b][1]]
        store(folder / "summary.csv", csv_bytes(rows))
        store(
            folder / "users.csv.gz",
            gzip.compress(csv_bytes(users), compresslevel=6, mtime=0),
        )
        if export:
            files = [*BASIC, "summary.csv", "users.csv.gz"]
            if (folder / "continuation.json").exists():
                files.append("continuation.json")
            target = d.RESULTS / config["study"]
            archive(folder, target, files)
            check_hashes(target)
            compact(target)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--partial", action="store_true", help="read only the completed blocks"
    )
    mode.add_argument(
        "--export", action="store_true", help="save a verified compact copy"
    )
    mode.add_argument(
        "--compact", action="store_true", help="check the portable archive"
    )
    args = cli.parse_args()
    if args.compact:
        check_hashes(args.folder)
        results = compact(args.folder)
    else:
        results = replay(args.folder, args.workers, args.partial, args.export)
    print(
        args.folder,
        "verified blocks",
        len(results),
        "frames",
        sum(int(r["frames"]) for r in results),
        "late",
        sum(int(r["late"]) for r in results),
    )
