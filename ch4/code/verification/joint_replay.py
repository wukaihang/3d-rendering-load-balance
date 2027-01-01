"""Measure and reconstruct 60 Hz replay of six REGIS assignments on four GPUs."""

import argparse
import csv
import gzip
import io
import json
import math
import os
import random
import statistics
import struct
import subprocess
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

from joint_placement import (
    DATA,
    EVENTS,
    GPUS,
    GRID,
    METHODS,
    SCENE,
    VIEWS,
    catalogue,
    conditions,
)
from verify_ranges import HERE, ROOT, digest, grouped, require

MODELS = HERE.parent / "model-library-31"
MAPPING = MODELS / "实测/placement31/placement.csv"
TRACE = ROOT / "ch3/results/validation/design/E5_REGIS.trace.csv"
DUTCH = Path("/tmp/ch3")
CASES = [
    (61, "pair"),
    (61, "split"),
    (61, "joint"),
    (67, "pair"),
    (67, "joint"),
    (71, "pair"),
]
STEPS = 180
PERIOD = 1000 / 60
GUARD = 256 << 20
CAPS = next(
    caps for mb, caps, total in conditions() if mb == 12000 and total == sum(caps)
)
FILES = [
    "config.json",
    "plans.csv",
    "cameras.csv",
    "audit.csv",
    "frames.csv.gz",
    "summary.csv",
    "users.csv.gz",
]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sources():
    files = [
        HERE / name
        for name in (
            "joint_replay.cu",
            "focal_replay.cu",
            "range_core.cuh",
            "joint_placement.py",
            "joint_replay.py",
        )
    ]
    files.extend(
        [
            TRACE,
            MAPPING,
            MODELS / "models.csv",
            EVENTS,
            DATA / "admission.csv",
            DATA / "joint.csv",
        ]
    )
    for folder in ("clipping", "renderer"):
        files.extend(
            p
            for p in (ROOT / "ch3/src" / folder).iterdir()
            if p.suffix in (".cu", ".cuh", ".hpp")
        )
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def schedule():
    # The kernel receives only cuts and masks. The CPU reconstructs the exact
    # bytes independently and checks the same binding against the inventory.
    rng = random.Random(20270103)
    options = catalogue()
    assignments = {}
    saved = {
        (r["layout"], int(r["users"])): r
        for r in read(DATA / "joint.csv")
        if int(r["total_limit"]) == sum(CAPS) and r["method"] == "reserve"
    }
    require(set(saved) == {("pair", 71), ("split", 61), ("joint", 67)}, "prefix limits")
    for n, layout in CASES:
        plan = METHODS["reserve"](options[layout], n, CAPS, sum(CAPS))
        require(plan is not None, (layout, n, "unplaceable"))
        if (layout, n) in saved:
            require(
                saved[layout, n]["plan"] == " ".join(f"{p.cut}/{p.mask}" for p in plan),
                "capacity plan",
            )
        assignments[n, layout] = plan
    result = []
    for rep in range(3):
        order = CASES.copy()
        rng.shuffle(order)
        for n, layout in order:
            result.append((rep, layout, assignments[n, layout], rng.randrange(2)))
    return result


def instructions(blocks):
    lines = [str(len(blocks))]
    manifest = [["block", "round", "layout", "users", "first_phase", "cuts_masks"]]
    for b, (rep, layout, plan, first) in enumerate(blocks):
        lines.append(" ".join(map(str, (b, len(plan), first, *CAPS))))
        lines.extend(f"{p.cut} {p.mask}" for p in plan)
        manifest.append(
            [
                b,
                rep,
                layout,
                len(plan),
                first,
                " ".join(f"{p.cut}/{p.mask}" for p in plan),
            ]
        )
    return "\n".join(lines) + "\n", manifest


def table_bytes(rows):
    data = io.StringIO()
    csv.writer(data, lineterminator="\n").writerows(rows)
    return data.getvalue().encode()


def measure(args, command, manifest):
    models = read(MODELS / "models.csv")
    paths = [DUTCH / "cells.bin", DUTCH / "dgm/cells.bin"]
    paths.extend(args.library / (x["model"] + ".bin") for x in models[2:])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for m, sha in zip(models, pool.map(digest, paths), strict=True):
            require(m["sha256"] == sha, m["model"])
    cards = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    require(
        len(cards) == 4 and all(int(row.split(",")[2]) < 100 for row in cards),
        "four idle cards",
    )
    config = {
        "sources": sources(),
        "binary": digest(args.worker),
        "cards": cards,
        "compiler": subprocess.check_output(["nvcc", "--version"], text=True),
    }
    args.folder.mkdir(exist_ok=False)
    (args.folder / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    (args.folder / "plans.csv").write_bytes(table_bytes(manifest))
    subprocess.run(
        [args.worker.resolve(), paths[0], TRACE, MAPPING, args.library, args.folder],
        env=dict(os.environ, PARALLEL_LISTS="1", CUDA_VISIBLE_DEVICES="0,1,2,3"),
        input=command,
        text=True,
        check=True,
    )
    raw = (args.folder / "frames.csv").read_bytes()
    (args.folder / "frames.csv.gz").write_bytes(gzip.compress(raw, mtime=0))


def camera_bins(folder):
    def fp32(bits):
        return struct.unpack("<f", struct.pack("<I", int(bits)))[0]

    events = grouped(EVENTS, SCENE)
    rows = read(folder / "cameras.csv")
    require(len(rows) == 360, "camera count")
    result = []
    for v, view in enumerate(VIEWS):
        edges = [fp32(row["bits"]) for row in events["REGIS", view, "0"]]
        bins = []
        for i, row in enumerate(rows[v * 90 : (v + 1) * 90]):
            depth = fp32(row["depth_bits"])
            idx = bisect_right(edges, depth) - 1
            require(
                math.isfinite(depth)
                and 0 <= idx < GRID
                and (int(row["view"]), int(row["frame"]), int(row["bin"]))
                == (v, i, idx),
                "camera bin",
            )
            bins.append(idx)
        result.append(bins)
    return result


def routes(plan, bins):
    # The left two cards own [0, cut), including equality at the lower end.
    return [
        [p.mask if idx < p.cut else 15 ^ p.mask for idx in bins[u % 4]]
        for u, p in enumerate(plan)
    ]


def inventory(folder, blocks, bins):
    models = read(MODELS / "models.csv")
    mapping = read(MAPPING)
    background = [0] * 4
    for model, binding in zip(models, mapping, strict=True):
        require(binding["model"] == model["model"], "model order")
        cards = (
            GPUS
            if model["model"] == "REGIS"
            else (int(binding["first"]), int(binding["second"]))
        )
        for g in cards:
            background[g] += int(model["cell_bytes"])
    audit = read(folder / "audit.csv")
    require(len(audit) == len(blocks) * 4, "incomplete audits")
    for block, (_, _, plan, _) in enumerate(blocks):
        masks = Counter(mask for row in routes(plan, bins) for mask in row)
        for g in GPUS:
            row = {k: int(v) for k, v in audit[block * 4 + g].items()}
            need = sum(p.sizes[g] for p in plan)
            require(
                (row["block"], row["gpu"], row["models"], row["background"])
                == (block, g, 31, background[g]),
                "background",
            )
            require(
                row["bytes"] == need <= min(CAPS[g], row["free_before"] - GUARD)
                and row["free_after"] >= GUARD,
                "memory",
            )
            checks = sum(count for mask, count in masks.items() if mask & (1 << g))
            require(row["checks"] == checks and row["errors"] == 0, "pixel check")
    return sum(int(r["checks"]) for r in audit)


def quantile(values, q):
    return round(statistics.quantiles(values, n=100, method="inclusive")[q - 1], 6)


def replay(rows, block, rep, layout, plan, phase, bins):
    masks = routes(plan, bins)
    n = len(plan)
    latency = [[] for _ in plan]
    busy = [0.0] * 4
    last = [0.0] * 4
    for tick in range(STEPS):
        group = [next(rows) for _ in plan]
        queue = [0] * 4
        for j in range(n):
            u = (tick + j) % n
            camera = (tick + (u * STEPS // n if phase else 0)) % 90
            mask = masks[u][camera]
            order = [(tick + j + k) % 4 for k in GPUS]
            g = min((i for i in order if mask & (1 << i)), key=queue.__getitem__)
            r = group[u]
            require(
                list(map(int, r[:7])) == [block, phase, tick, u, camera, g, queue[g]],
                ("request or routing", block, phase, tick, u),
            )
            queue[g] += 1
            start, end = map(float, r[7:])
            require(
                0 <= start <= end
                and math.isfinite(end)
                and tick * PERIOD + start + 2e-6 >= last[g],
                "overlapping work",
            )
            last[g] = tick * PERIOD + end
            busy[g] += end - start
            latency[u].append(end)
    users = []
    for u, times in enumerate(latency):
        streaks = [
            sum(1 for _ in group)
            for late, group in groupby(t > PERIOD for t in times)
            if late
        ]
        users.append(
            [
                block,
                phase,
                u,
                sum(streaks),
                max(streaks, default=0),
                quantile(times, 99),
            ]
        )
    all_times = [t for times in latency for t in times]
    summary = [
        block,
        rep,
        layout,
        n,
        phase,
        len(all_times),
        sum(x[3] for x in users),
        max(x[3] for x in users),
        sum(x[3] * 100 > STEPS for x in users),
        max(x[4] for x in users),
        quantile(all_times, 95),
        quantile(all_times, 99),
        max(all_times),
        round(sum(busy), 6),
        round(max(busy), 6),
        sum(len(set(row)) == 2 for row in masks),
    ]
    return summary, users


def verify(folder, blocks, manifest, save):
    require(
        json.loads((folder / "config.json").read_text())["sources"] == sources(),
        "source or input changed",
    )
    require(
        (folder / "plans.csv").read_bytes() == table_bytes(manifest),
        "plan order or binding",
    )
    bins = camera_bins(folder)
    checks = inventory(folder, blocks, bins)
    summary = [
        [
            "block",
            "round",
            "layout",
            "users",
            "phase",
            "frames",
            "late",
            "worst_late",
            "users_over_1pct",
            "max_streak",
            "p95_ms",
            "p99_ms",
            "max_ms",
            "service_ms",
            "max_worker_ms",
            "both_sides",
        ]
    ]
    users = [["block", "phase", "user", "late", "max_streak", "p99_ms"]]
    with gzip.open(folder / "frames.csv.gz", "rt") as stream:
        rows = csv.reader(stream)
        header = [
            "block",
            "phase",
            "tick",
            "user",
            "camera",
            "gpu",
            "position",
            "start_ms",
            "end_ms",
        ]
        require(next(rows) == header, "frame header")
        for b, (rep, layout, plan, first) in enumerate(blocks):
            for phase in (first, 1 - first):
                result, sessions = replay(rows, b, rep, layout, plan, phase, bins)
                summary.append(result)
                users.extend(sessions)
        require(next(rows, None) is None, "extra frame")
    for name, records in (("summary.csv", summary), ("users.csv.gz", users)):
        content = table_bytes(records)
        path = folder / name
        if save:
            with path.open("xb") as stream:
                stream.write(
                    gzip.compress(content, mtime=0) if name.endswith(".gz") else content
                )
        actual = path.read_bytes()
        require(
            (gzip.decompress(actual) if name.endswith(".gz") else actual) == content,
            name,
        )
    checksum = "".join(f"{digest(folder / name)}  {name}\n" for name in FILES)
    if save:
        with (folder / "SHA256SUMS").open("x") as stream:
            stream.write(checksum)
    require((folder / "SHA256SUMS").read_text() == checksum, "changed measurements")
    print("Pixel checks", checks, "frames", sum(r[5] for r in summary[1:]))
    print("users layout phase passed late worst_late median_p99_ms max_ms both_sides")
    for n, layout in CASES:
        for phase in (0, 1):
            subset = [r for r in summary[1:] if r[2:5] == [layout, n, phase]]
            print(
                n,
                layout,
                phase,
                sum(not r[8] for r in subset),
                sum(r[6] for r in subset),
                max(r[7] for r in subset),
                statistics.median(r[11] for r in subset),
                max(r[12] for r in subset),
                subset[0][-1],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=DATA / "joint-replay")
    cli.add_argument(
        "--worker", type=Path, help="run a compiled CUDA worker in a new directory"
    )
    cli.add_argument("--library", type=Path, default=ROOT / "runs/region-library-31")
    args = cli.parse_args()
    blocks = schedule()
    command, manifest = instructions(blocks)
    if args.worker:
        measure(args, command, manifest)
    verify(args.folder, blocks, manifest, save=bool(args.worker))
