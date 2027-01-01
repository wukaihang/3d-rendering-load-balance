"""Verify the compact four-GPU records and recalculate the paired comparisons."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import statistics
import sys
from itertools import product
from pathlib import Path
from zipfile import ZipFile, ZipInfo

CH4 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CH4 / "src" / "model-library-31"))
sys.path.insert(0, str(CH4 / "tests" / "model-library-31"))

from experiment import BUDGET, GPUS, HERE, LENGTH, check, digest, read
from experiment_sessions import make_sessions
from rolling import ABLATIONS, MODES, POLICIES, costs, layout, plans, sources
from verify_rolling import check_controls, margin_for
from verify_sessions import percentile
from versions import verify_drivers

ROOT = HERE.parents[1] / "results" / "model-library-31"
CASES = {
    "fixed": ("fixed", 41001, 3, 180, list(MODES), list(POLICIES)),
    "balanced": ("balanced", 41001, 3, 180, list(MODES), list(POLICIES)),
    "confirm75": ("balanced", 72001, 60, 3600, ["sync75"], ["rolling"]),
    "feedback75": (
        "balanced",
        87001,
        60,
        3600,
        ["sync75"],
        ["immediate", "rolling", "no_feedback"],
    ),
    "paired": ("balanced", 83001, 20, 180, list(MODES), ["immediate", "rolling"]),
    "ablation": (
        "balanced",
        84001,
        20,
        180,
        ["sync75", "together"],
        ["rolling", *ABLATIONS],
    ),
}
WITH_LOGS = ("paired", "ablation")
FILES = [
    "config.json",
    "sessions.csv",
    "blocks.csv",
    "summary.csv",
    "users.csv",
    *(f"{g}.inventory.csv" for g in GPUS),
]


def sync_ticks(folder, records):
    """Reduce the fully synchronized GPU logs to one row per release."""
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(
        [
            "block",
            "policy",
            "tick",
            "builds",
            "tables",
            "late",
            "service_ms",
            "peak_worker_ms",
            "last_ms",
        ]
    )
    for r in records:
        if r["mode"] != "together":
            continue
        busy = [[0.0] * len(GPUS) for _ in range(180)]
        last = [0.0] * 180
        late = [0] * 180
        tables = [0] * 180
        builds = [0] * 180
        with ZipFile(folder / f"{int(r['block']):04d}.zip") as z:
            for g in GPUS:
                frames = io.StringIO(z.read(f"{g}.frames.csv").decode())
                for f in csv.DictReader(frames):
                    tick = int(f["tick"])
                    end = float(f["end_ms"])
                    last[tick] = max(last[tick], end)
                    late[tick] += end > BUDGET
                    builds[tick] += int(f["build"])
                    tables[tick] += int(f["table"])
                    busy[tick][g] += end - float(f["start_ms"])
        for i, times in enumerate(busy):
            writer.writerow(
                [
                    r["block"],
                    r["policy"],
                    i,
                    builds[i],
                    tables[i],
                    late[i],
                    round(sum(times), 6),
                    round(max(times), 6),
                    last[i],
                ]
            )
    return gzip.compress(data.getvalue().encode(), mtime=0)


def check_ticks(folder, summaries):
    ticks = read(folder / "sync_ticks.csv.gz")
    selected = [s for s in summaries if s["mode"] == "together"]
    check(len(ticks) == len(selected) * 180, "synchronous tick count")
    for index, row in enumerate(selected):
        samples = ticks[index * 180 : (index + 1) * 180]
        tables = deferred = 0
        for i, t in enumerate(samples):
            check(
                (t["block"], t["policy"], int(t["tick"]))
                == (row["block"], row["policy"], i),
                "tick order",
            )
            builds = int(t["builds"])
            if i % LENGTH == 0:
                tables = 0
            else:
                deferred += builds
            tables += builds
            check(0 <= builds <= tables == int(t["tables"]) <= 62, "tick table count")
            check((float(t["last_ms"]) > BUDGET) == (int(t["late"]) > 0), "last frame")
            check(
                0 < float(t["peak_worker_ms"]) <= float(t["last_ms"]) + 1e-6,
                "tick worker time",
            )
        for col, field in (
            ("tables", "table_frames"),
            ("builds", "builds"),
            ("late", "late"),
        ):
            check(sum(int(t[col]) for t in samples) == int(row[field]), field)
        check(deferred == int(row["deferred"]), "deferred count")
        check(
            abs(sum(float(t["service_ms"]) for t in samples) - float(row["service_ms"]))
            < 1e-5,
            "tick service total",
        )
        check(
            max(float(t["last_ms"]) for t in samples) == float(row["max_ms"]),
            "max latency",
        )


def record_names(folder, case):
    if case == "feedback75" and (folder / "attempts.csv").is_file():
        return [*FILES, "attempts.csv"]
    return FILES


def export(folder, case):
    dest = ROOT / case
    items = read(HERE / "models.csv")
    checked(case, items, costs(items), raw=folder)
    records = read(folder / "blocks.csv")
    for r in records:
        archive = folder / f"{int(r['block']):04d}.zip"
        check(digest(archive) == r["sha256"], archive)
    files = {}
    for name in record_names(folder, case):
        data = (folder / name).read_bytes()
        if name == "users.csv":
            name += ".gz"
            data = gzip.compress(data, mtime=0)
        files[name] = data
    if case in WITH_LOGS:
        # Preserve the measured ZIP bytes, including the hashes in blocks.csv.
        bundle = io.BytesIO()
        with ZipFile(bundle, "w") as archive:
            for record in records:
                name = f"{int(record['block']):04d}.zip"
                archive.writestr(ZipInfo(name), (folder / name).read_bytes())
        files["blocks.zip"] = bundle.getvalue()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode()
    if case == "balanced":
        files["sync_ticks.csv.gz"] = sync_ticks(folder, records)
    for name, data in files.items():
        path = dest / name
        if path.exists():
            check(path.read_bytes() == data, f"existing record differs: {path}")
    dest.mkdir(exist_ok=True)
    for name, data in files.items():
        path = dest / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)


def checked(case, items, coeff, raw=None):
    folder = raw or ROOT / case
    if not raw:
        names = [
            "users.csv.gz" if n == "users.csv" else n
            for n in record_names(folder, case)
        ]
        if case in WITH_LOGS:
            names.append("blocks.zip")
        check(
            (folder / "SHA256SUMS").read_text().splitlines()
            == [f"{digest(folder / n)}  {n}" for n in names],
            f"changed records: {case}",
        )
    config = json.loads((folder / "config.json").read_text())
    keys = ("layout", "first_seed", "seeds", "steps", "modes", "policies")
    check(
        tuple(config[k] for k in keys) == CASES[case], "unexpected experimental design"
    )
    verify_drivers(config["sources"], sources())
    check_controls(config, coeff)
    mapping = layout(items, coeff, config["layout"])
    sessions = make_sessions(items, mapping)
    check(
        len(sessions) == 62 and all(len(set(pair)) == 2 for pair in mapping.values()),
        "replicas",
    )
    check(
        read(folder / "sessions.csv")
        == [{k: str(v) for k, v in s.items()} for s in sessions],
        "bindings",
    )
    limits = []
    for g in GPUS:
        jobs = [s for s in sessions if s["gpu"] == g]
        inventory = read(folder / f"{g}.inventory.csv")
        limits.append(int(inventory[0]["capacity"]))
        for rec, job in zip(inventory, jobs, strict=True):
            check(
                int(rec["session"]) == job["session"]
                and rec["model"] == items[job["model"]]["model"],
                "inventory",
            )
            check(
                int(rec["checked_frames"]) == 180 * (LENGTH + 1)
                and int(rec["errors"]) == 0,
                "pixel check",
            )
    steps = config["steps"]
    summaries = read(folder / "summary.csv")
    index = read(folder / "blocks.csv")
    users = read(folder / ("users.csv" if raw else "users.csv.gz"))
    check(len(users) == len(summaries) * 62, "missing user records")
    for b, (design, rec, row) in enumerate(
        zip(plans(config), index, summaries, strict=True)
    ):
        seed, mode, policy = design
        check(all(0 < int(rec[f"gpu{g}"]) < limits[g] for g in GPUS), "memory")
        for r in (rec, row):
            check(
                (int(r["block"]), int(r["seed"]), r["mode"], r["policy"])
                == (b, seed, mode, policy),
                "unpaired block",
            )
        subset = users[b * 62 : (b + 1) * 62]
        for sid, u in enumerate(subset):
            check(
                int(u["block"]) == b and int(u["session"]) == sid, "out-of-order user"
            )
            check(
                0 <= int(u["max_streak"]) <= int(u["late"]) <= steps,
                "invalid late count",
            )
            check(0 < float(u["p99_ms"]) <= float(row["max_ms"]), "user P99")
        late = [int(u["late"]) for u in subset]
        check(
            int(row["frames"]) == 62 * steps and int(row["late"]) == sum(late),
            "frame total",
        )
        check(
            int(row["worst_late"]) == max(late)
            and int(row["max_streak"]) == max(int(u["max_streak"]) for u in subset),
            "worst user",
        )
        check(
            int(row["users_over_1pct"]) == sum(n * 100 > steps for n in late),
            "user criterion",
        )
        check(
            0 < float(row["p95_ms"]) <= float(row["p99_ms"]) <= float(row["max_ms"]),
            "percentile order",
        )
        total, peak = float(row["service_ms"]), float(row["max_worker_ms"])
        check(0 < peak <= total <= len(GPUS) * peak, "worker time")
        if case == "feedback75":
            check(
                total / int(row["frames"])
                <= float(row["mean_ms"])
                <= float(row["max_ms"]),
                "mean response",
            )
        check(
            0
            <= int(row["deferred"])
            <= int(row["builds"])
            <= int(row["table_frames"])
            <= 62 * steps,
            "table builds",
        )
        if policy not in ("rolling", *ABLATIONS):
            check(not int(row["deferred"]), "unexpected deferred build")
    if case == "balanced" and not raw:
        check_ticks(folder, summaries)
    return summaries


def paired_effects(rows, case="paired"):
    """Keep every policy and load for a given seed together when resampling."""
    _, first, count, _, modes, policies = CASES[case]
    seeds = range(first, first + count)
    index = {(int(r["seed"]), r["mode"], r["policy"]): r for r in rows}
    expected = {(s, m, p) for s in seeds for m in modes for p in policies}
    check(len(index) == len(rows) and index.keys() == expected, "unpaired seed")
    rng = random.Random({"paired": 20270101, "ablation": 20270102}[case])
    draws = [rng.choices(range(count), k=count) for _ in range(10_000)]
    for mode, policy in product(modes, policies[1:]):
        before = [index[s, mode, policies[0]] for s in seeds]
        after = [index[s, mode, policy] for s in seeds]
        base = [float(r["service_ms"]) for r in before]
        work = [float(r["service_ms"]) for r in after]
        differences = {
            name: [float(b[name]) - float(a[name]) for a, b in zip(before, after)]
            for name in ("p99_ms", "start_p99_ms", "update_p99_ms")
        }
        # The saving is a ratio of two medians. P99 uses the median of
        # within-seed differences, preserving the randomized execution order.
        savings, shifts = [], []
        for sample in draws:
            baseline = statistics.median(base[i] for i in sample)
            treatment = statistics.median(work[i] for i in sample)
            savings.append(100 * (1 - treatment / baseline))
            shifts.append(statistics.median(differences["p99_ms"][i] for i in sample))
        yield {
            "mode": mode,
            "policy": policy,
            "saving_pct": 100 * (1 - statistics.median(work) / statistics.median(base)),
            "saving_lo": percentile(savings, 0.025),
            "saving_hi": percentile(savings, 0.975),
            "saved_pairs": sum(b < a for a, b in zip(base, work)),
            "p99_delta_ms": statistics.median(differences["p99_ms"]),
            "p99_lo": percentile(shifts, 0.025),
            "p99_hi": percentile(shifts, 0.975),
            "p99_up_pairs": sum(d > 0 for d in differences["p99_ms"]),
            "start_delta_ms": statistics.median(differences["start_p99_ms"]),
            "update_delta_ms": statistics.median(differences["update_p99_ms"]),
        }


def paired_logs(bundle, records, subset):
    for row in subset:
        block = int(row["block"])
        data = bundle.read(f"{block:04d}.zip")
        check(hashlib.sha256(data).hexdigest() == records[block]["sha256"], "raw ZIP")
        with ZipFile(io.BytesIO(data)) as archive:
            for gpu in GPUS:
                frames = csv.reader(
                    io.StringIO(archive.read(f"{gpu}.frames.csv").decode())
                )
                check(next(frames)[-2:] == ["start_ms", "end_ms"], "frame times")
                ticks = csv.DictReader(
                    io.StringIO(archive.read(f"{gpu}.ticks.csv").decode())
                )
                yield frames, ticks


def paired_users(rows, case="paired"):
    """Compare the same session and phase in each pair before pooling seeds."""
    users = read(ROOT / case / "users.csv.gz")
    delays = {}
    for user in users:
        row = rows[int(user["block"])]
        key = (row["mode"], int(row["seed"]), int(user["session"]), row["policy"])
        delays[key] = float(user["p99_ms"])
    _, first, count, _, modes, policies = CASES[case]
    for mode, policy in product(modes, policies[1:]):
        changes = []
        for sid in range(62):
            delta = [
                delays[mode, s, sid, policy] - delays[mode, s, sid, policies[0]]
                for s in range(first, first + count)
            ]
            changes.append(statistics.median(delta))
        yield {
            "mode": mode,
            "policy": policy,
            "p99_up_sessions": sum(d > 0 for d in changes),
            "median_delta_ms": statistics.median(changes),
            "min_delta_ms": min(changes),
            "min_session": changes.index(min(changes)),
            "max_delta_ms": max(changes),
            "max_session": changes.index(max(changes)),
        }


def paired_timing(rows, case="paired"):
    """Split mean response into waiting and service and check the batch forecasts."""
    folder = ROOT / case
    records = read(folder / "blocks.csv")
    _, _, _, steps, modes, policies = CASES[case]
    with ZipFile(folder / "blocks.zip") as bundle:
        for mode, policy in product(modes, policies):
            subset = [r for r in rows if (r["mode"], r["policy"]) == (mode, policy)]
            margin = margin_for(policy)
            count = over_target = built_over_target = 0
            start_late = 0
            waiting = response = 0.0
            raw, corrected = [], []
            for frames, ticks in paired_logs(bundle, records, subset):
                build_ticks = set()
                for frame in frames:
                    count += 1
                    waiting += float(frame[-2])
                    response += float(frame[-1])
                    if float(frame[-1]) > BUDGET and int(frame[2]) % LENGTH == 0:
                        start_late += 1
                    if frame[4] == "1":
                        build_ticks.add(int(frame[0]))
                for t, tick in enumerate(ticks):
                    cost = float(tick["estimated_ms"])
                    predicted = float(tick["scale"]) * cost
                    actual = float(tick["service_ms"])
                    raw.append(actual - cost)
                    corrected.append(actual - predicted)
                    if float(tick["lag_ms"]) + predicted > BUDGET - margin:
                        over_target += 1
                        built_over_target += t in build_ticks
            check(count == sum(int(r["frames"]) for r in subset), "paired frames")
            check(len(raw) == steps * len(GPUS) * len(subset), "paired ticks")
            total = sum(float(r["service_ms"]) for r in subset)
            check(abs(response - waiting - total) < 1e-4, "response accounting")
            yield {
                "mode": mode,
                "policy": policy,
                "mean_response_ms": response / count,
                "mean_wait_ms": waiting / count,
                "mean_service_ms": total / count,
                "raw_mae_ms": statistics.mean(map(abs, raw)),
                "corrected_mae_ms": statistics.mean(map(abs, corrected)),
                "raw_under_p95_ms": percentile([max(0, e) for e in raw], 0.95),
                "corrected_under_p95_ms": percentile(
                    [max(0, e) for e in corrected], 0.95
                ),
                "over_margin": sum(e > margin for e in corrected),
                "over_target": over_target,
                "build_ticks_over_target": built_over_target,
                "late": sum(int(r["late"]) for r in subset),
                "start_late": start_late,
                "failed_runs": sum(int(r["users_over_1pct"]) > 0 for r in subset),
            }


def ablation_summary(rows):
    """Apply the late-frame cap per session before pooling independent runs."""
    modes, policies = CASES["ablation"][-2:]
    for mode, policy in product(modes, policies):
        subset = [r for r in rows if (r["mode"], r["policy"]) == (mode, policy)]
        yield {
            "mode": mode,
            "policy": policy,
            "passed": sum(int(r["users_over_1pct"]) == 0 for r in subset),
            "late": sum(int(r["late"]) for r in subset),
            "worst_late": max(int(r["worst_late"]) for r in subset),
            "over_1pct": sum(int(r["users_over_1pct"]) for r in subset),
            "p99_ms": statistics.median(float(r["p99_ms"]) for r in subset),
            "service_ms": statistics.median(float(r["service_ms"]) for r in subset),
            "builds": sum(int(r["builds"]) for r in subset),
            "deferred": sum(int(r["deferred"]) for r in subset),
        }


def synchronous_budget(coeff):
    """Price the same profitable first-frame builds with three P1 estimators."""
    items = read(HERE / "models.csv")
    mapping = layout(items, coeff, "balanced")

    def average(model, method):
        start, update = coeff[model, method]
        return (start + (LENGTH - 1) * update) / LENGTH

    unit = statistics.mean(average(i, 0) for i in mapping)
    for gpu in GPUS:
        models = [i for i, cards in mapping.items() if gpu in cards]
        chosen = [(i, int(average(i, 1) < average(i, 0))) for i in models]
        yield {
            "gpu": gpu,
            "sessions": len(models),
            "profitable": sum(method for _, method in chosen),
            "count_ms": len(models) * unit,
            "mean_ms": sum(average(*key) for key in chosen),
            "start_ms": sum(coeff[key][0] for key in chosen),
        }


def print_records(label, records):
    for i, record in enumerate(records):
        if i == 0:
            print(label, *record)
        values = (round(v, 4) if isinstance(v, float) else v for v in record.values())
        print(label, *values)


def lower_bound(passed, n):
    """One-sided 95% Clopper-Pearson lower endpoint."""
    if passed == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(passed, n + 1)
        )
        if tail < 0.05:
            lo = p
        else:
            hi = p
    return hi


def report(cases):
    items = read(HERE / "models.csv")
    coeff = costs(items)
    for case in cases:
        rows = checked(case, items, coeff)
        if case in WITH_LOGS:
            print_records(case, paired_effects(rows, case))
            print_records("session", paired_users(rows, case))
            if case == "ablation":
                print_records("ablation_summary", ablation_summary(rows))
                print_records("first_frame", synchronous_budget(coeff))
            print_records("timing", paired_timing(rows, case))
            continue
        if case == "feedback75":
            for policy in CASES[case][-1]:
                subset = [r for r in rows if r["policy"] == policy]
                passed = sum(not int(r["users_over_1pct"]) for r in subset)
                print(
                    case,
                    policy,
                    passed,
                    "/",
                    len(subset),
                    "lower",
                    round(lower_bound(passed, len(subset)), 6),
                    "late",
                    sum(int(r["late"]) for r in subset),
                    "worst",
                    max(int(r["worst_late"]) for r in subset),
                )
            continue
        if case == "confirm75":
            passed = sum(not int(r["users_over_1pct"]) for r in rows)
            print(
                "confirm75",
                passed,
                "/",
                len(rows),
                "lower",
                round(lower_bound(passed, len(rows)), 6),
                "frames",
                sum(int(r["frames"]) for r in rows),
                "late",
                sum(int(r["late"]) for r in rows),
                "worst",
                max(int(r["worst_late"]) for r in rows),
                "max_streak",
                max(int(r["max_streak"]) for r in rows),
            )
            for name in ("p95_ms", "p99_ms", "start_p99_ms", "update_p99_ms", "max_ms"):
                samples = [float(r[name]) for r in rows]
                print(
                    name,
                    "median",
                    round(statistics.median(samples), 3),
                    "max",
                    round(max(samples), 3),
                )
            continue
        print(
            case,
            "mode | rolling service | saving vs key | saving vs immediate | P99 | late",
        )
        for mode in MODES:
            selected = [r for r in rows if r["mode"] == mode]
            rolling = [r for r in selected if r["policy"] == "rolling"]
            values = {
                policy: statistics.median(
                    float(r["service_ms"]) for r in selected if r["policy"] == policy
                )
                for policy in POLICIES
            }
            total = values["rolling"]
            print(
                mode,
                round(total, 2),
                round(100 * (1 - total / values["key"]), 2),
                round(100 * (1 - total / values["immediate"]), 2),
                round(statistics.median(float(r["p99_ms"]) for r in rolling), 3),
                sum(int(r["late"]) for r in rolling),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=list(CASES))
    cli.add_argument(
        "--export", type=Path, help="copy the verified compact records for one case"
    )
    args = cli.parse_args()
    if args.export:
        check(bool(args.case), "specify --case to save results")
        export(args.export, args.case)
    if args.case:
        report([args.case])
    else:
        report([c for c in CASES if c != "feedback75" or (ROOT / c).exists()])
