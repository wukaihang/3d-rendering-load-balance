"""Pair each of the 62 sessions by seed, model, phase and GPU in the long replay."""

import argparse
import gzip
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import report
from replay import BUDGET, check, d, percentile, record_reader, rounded

SOURCE = report.original.ROOT / report.FEEDBACK
TARGET = d.RESULTS / "feedback-sessions"
METRICS = (
    "p99_ms",
    "start_p99_ms",
    "update_p99_ms",
    "update_wait_p99_ms",
    "mean_wait_ms",
    "mean_service_ms",
    "mean_response_ms",
)


def measure(folder, record):
    path = folder / f"{int(record['block']):04d}.zip"
    check(d.digest(path) == record["sha256"], "raw ZIP hash")
    shifts = d.phases(int(record["seed"]), "sync75", 62)
    roster = d.read(SOURCE / "sessions.csv")
    start = [[] for _ in roster]
    update = [[] for _ in roster]
    waits = [[] for _ in roster]
    start_wait = [0.0] * 62
    with ZipFile(path) as archive:
        for gpu in d.GPUS:
            frames = record_reader(
                archive, gpu, "frames", "tick,session,input,table,build,start_ms,end_ms"
            )
            for tick, sid, edit, _, _, begin, end in frames:
                i = int(sid)
                check(
                    int(roster[i]["gpu"]) == gpu
                    and int(edit) == (int(tick) + shifts[i]) % 180,
                    "wrong phase or GPU",
                )
                if int(edit) % d.LENGTH == 0:
                    start[i].append(float(end))
                    start_wait[i] += float(begin)
                else:
                    update[i].append(float(end))
                    waits[i].append(float(begin))
    rows = []
    for i, session in enumerate(roster):
        check(len(start[i]) == 240 and len(update[i]) == 3360, "frame counts")
        delays = start[i] + update[i]
        waiting = start_wait[i] + sum(waits[i])
        response = sum(delays)
        rows.append(
            rounded(
                {
                    "block": record["block"],
                    "seed": record["seed"],
                    "policy": record["policy"],
                    "session": i,
                    "gpu": session["gpu"],
                    "model": d.catalog()[int(session["model"])]["model"],
                    "phase": shifts[i],
                    "late": sum(ms > BUDGET for ms in delays),
                    "p99_ms": percentile(delays, 0.99),
                    "start_p99_ms": percentile(start[i], 0.99),
                    "update_p99_ms": percentile(update[i], 0.99),
                    "update_wait_p99_ms": percentile(waits[i], 0.99),
                    "mean_wait_ms": waiting / len(delays),
                    "mean_service_ms": (response - waiting) / len(delays),
                    "mean_response_ms": response / len(delays),
                }
            )
        )
    return rows


def compare(rows):
    by_key = {(int(r["session"]), int(r["seed"]), r["policy"]): r for r in rows}
    check(len(by_key) == len(rows) == 180 * 62, "sessions")
    for before, after in report.pairs(report.FEEDBACK):
        for sid in range(62):
            pairs = [
                (by_key[sid, seed, before], by_key[sid, seed, after])
                for seed in range(87001, 87061)
            ]
            for a, b in pairs:
                check(all(a[k] == b[k] for k in ("phase", "model", "gpu")), "unpaired")
            first = pairs[0][0]
            result = {k: first[k] for k in ("session", "model", "gpu")}
            result.update(baseline=before, variant=after)
            for name in METRICS:
                diff = [float(b[name]) - float(a[name]) for a, b in pairs]
                result[name + "_delta"] = median(diff)
                result[name + "_up"] = sum(x > 0 for x in diff)
            yield rounded(result)


def extract(folder, out, workers):
    blocks = d.read(SOURCE / "blocks.csv")
    check(d.read(folder / "blocks.csv") == blocks, "wrong feedback run")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = pool.map(measure, repeat(folder), blocks)
        rows = [r for group in groups for r in group]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "sessions.csv.gz").write_bytes(
            gzip.compress(report.v.csv_bytes(rows), mtime=0)
        )
        (stage / "paired.csv").write_bytes(report.v.csv_bytes(list(compare(rows))))
        verify(stage, summarize=False)
        report.v.archive(stage, out, ["sessions.csv.gz", "paired.csv"])


def verify(out, summarize=True):
    rows = d.read(out / "sessions.csv.gz")
    roster = d.read(SOURCE / "sessions.csv")
    blocks = d.read(SOURCE / "summary.csv")
    phases = [d.phases(int(b["seed"]), b["mode"], 62) for b in blocks]
    for r, user in zip(rows, d.read(SOURCE / "users.csv.gz"), strict=True):
        check(
            all(r[k] == user[k] for k in ("block", "session", "late", "p99_ms")),
            "session mismatch",
        )
        b, i = int(r["block"]), int(r["session"])
        check(
            r["seed"] == blocks[b]["seed"]
            and r["policy"] == blocks[b]["policy"]
            and r["gpu"] == roster[i]["gpu"]
            and int(r["phase"]) == phases[b][i]
            and r["model"] == d.catalog()[int(roster[i]["model"])]["model"],
            "session binding",
        )
        check(
            abs(
                float(r["mean_wait_ms"])
                + float(r["mean_service_ms"])
                - float(r["mean_response_ms"])
            )
            <= 1.1e-6,
            "latency split",
        )
    for b, summary in enumerate(blocks):
        users = rows[62 * b : 62 * (b + 1)]
        for col, target in (
            ("mean_response_ms", float(summary["mean_ms"])),
            ("mean_service_ms", float(summary["service_ms"]) / int(summary["frames"])),
        ):
            check(
                abs(sum(float(u[col]) for u in users) / 62 - target) <= 1.1e-6,
                "time reconciliation",
            )
    paired = list(compare(rows))
    check(
        (out / "paired.csv").read_bytes() == report.v.csv_bytes(paired),
        "paired statistics",
    )
    if not summarize:
        return
    for before, after in report.pairs(report.FEEDBACK):
        print(before, after)
        group = [r for r in paired if r["baseline"] == before]
        for metric in METRICS:
            delta = [r[metric + "_delta"] for r in group]
            largest = group[delta.index(max(delta))]
            print(
                metric,
                "increased",
                sum(x > 0 for x in delta),
                "min/median/max",
                min(delta),
                median(delta),
                max(delta),
                largest["session"],
                largest["model"],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--out", type=Path, default=TARGET)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    if args.raw:
        extract(args.raw, args.out, args.workers)
    report.v.check_hashes(args.out)
    verify(args.out)
