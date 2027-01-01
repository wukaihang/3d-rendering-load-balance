"""Check the interrupted run separately and report only the complete replay."""

import csv
import gzip
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "verification"))

from joint_replay import (
    CASES,
    DATA,
    camera_bins,
    digest,
    instructions,
    inventory,
    read,
    replay,
    require,
    schedule,
    verify,
)


def check_first(folder, complete, blocks):
    shared = ["config.json", "plans.csv", "cameras.csv"]
    for name in shared:
        require(digest(folder / name) == digest(complete / name), ("repeat", name))
    names = [*shared, "audit.csv", "frames.csv.gz"]
    require(
        (folder / "SHA256SUMS").read_text().splitlines()
        == [f"{digest(folder / name)}  {name}" for name in names],
        "changed first run",
    )
    bins = camera_bins(folder)
    # Block 6 finished its pixel audit but left no complete timing records.
    checks = inventory(folder, blocks[:7], bins)
    results = []
    with gzip.open(folder / "frames.csv.gz", "rt") as stream:
        rows = csv.reader(stream)
        with gzip.open(complete / "frames.csv.gz", "rt") as reference:
            require(next(rows) == next(csv.reader(reference)), "frame header")
        for b, (rep, layout, plan, first) in enumerate(blocks[:6]):
            for phase in (first, 1 - first):
                summary, _ = replay(rows, b, rep, layout, plan, phase, bins)
                results.append(summary)
        require(next(rows, None) is None, "unaccounted first-run records")
    print(
        "Interrupted run: checks, frames, late, max ms",
        checks,
        sum(r[5] for r in results),
        sum(r[6] for r in results),
        max(r[12] for r in results),
    )


def report():
    complete = DATA / "joint-replay"
    blocks = schedule()
    _, manifest = instructions(blocks)
    verify(complete, blocks, manifest, save=False)
    check_first(DATA / "joint-first", complete, blocks)
    rows = read(complete / "summary.csv")
    print("Complete run: users layout phase median_service_ms median_peak_worker_ms")
    for n, layout in CASES:
        for phase in ("0", "1"):
            subset = [
                r
                for r in rows
                if int(r["users"]) == n
                and r["layout"] == layout
                and r["phase"] == phase
            ]
            require(len(subset) == 3, "missing repetition")
            print(
                n,
                layout,
                phase,
                median(float(r["service_ms"]) for r in subset),
                median(float(r["max_worker_ms"]) for r in subset),
            )


if __name__ == "__main__":
    report()
