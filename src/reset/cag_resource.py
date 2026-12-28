"""Run and reduce E4 isolated jobs. Process startup and frame measurements are separate."""

from __future__ import annotations

import csv
import gzip
import os
import random
import subprocess
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = {
    "A": "job part frame gpu pinned allocate bytes ms file line live pinned_bytes observed",
    "R": "job part frame phase gpu ms observed observed_peak live peak simultaneous_peak pinned_bytes pinned_peak model_bytes boxes csr scratch slots capacity minimum prefix compact required",
    "F": "job part frame trace event ms malloc_ms grow wire",
}
JOB = "job source model first second third method cards repeat kind"
META = JOB + " start_utc seconds returncode devices"
DIMS = {"E2": 1512, "E3": 768, "E5": 5184, "pilot": 26}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def utc():
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def generate(design: Path, source: str):
    jobs = []
    for kind in ["isolated", "history"]:
        with (design / f"E4_{kind}.csv").open() as f:
            for r in csv.DictReader(f):
                if r["source"] != source:
                    continue
                jobs.append(
                    [
                        source,
                        r["model"],
                        r.get("trace", r.get("first")),
                        r.get("second", ""),
                        r.get("third", ""),
                        r["method"],
                        int(r["cards"]),
                        int(r["repeat"]),
                        kind,
                    ]
                )
    if source == "pilot":
        jobs = [
            ["E2", "REGIS", "s4d1v213", "", "", m, n, 1, "isolated"]
            for m in ("V", "final", "finalC", "list", "listH", "sorted", "sortedH", "top4HC")
            for n in (1, 2, 4)
        ]
        for z, w in ((1, 4), (4, 1)):
            jobs.append(
                [
                    "E2",
                    "REGIS",
                    f"s{z}d180v213",
                    f"s{w}d180v213",
                    f"s{z}d180v213",
                    "sortedH",
                    4,
                    1,
                    "history",
                ]
            )
    require(len(jobs) == DIMS[source], source + " job count")
    random.Random("CAG-20261227-" + source).shuffle(jobs)
    return [dict(zip(JOB.split(), [f"{source}_{i:05}", *v], strict=True)) for i, v in enumerate(jobs, 1)]


def run_chunk(binary, models, cache, design, jobs, stem):
    # One process, one method, one physical mask. Reuse immutable input files
    # only. Host model preparation is separately timed and recorded.
    with (stem.with_suffix(".jobs.csv")).open("x") as m, (stem.with_suffix(".log")).open("x") as log:
        meta = csv.DictWriter(m, fieldnames=META.split(), lineterminator="\n")
        meta.writeheader()
        handles = {}
        with ExitStack() as stack:
            for k, fields in FIELDS.items():
                h = stack.enter_context(gzip.open(str(stem) + "." + k + ".csv.gz", "xb", compresslevel=2))
                h.write((",".join(fields.split()) + "\n").encode())
                handles[k] = h
            for row in jobs:
                n = int(row["cards"])
                traces = [row["first"]]
                if row["second"]:
                    traces += [row["second"], row["third"]]
                model = row["model"]
                base = design / (row["source"] + "_" + model)
                cmd = [
                    binary,
                    models[model],
                    cache / model,
                    str(base) + ".trace.csv",
                    str(base) + ".cases.txt",
                    row["method"],
                    str(n),
                    row["job"],
                    *traces,
                ]
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=",".join(map(str, range(n))),
                    CUDA_DEVICE_ORDER="PCI_BUS_ID",
                    PARALLEL_LISTS="1",
                )
                t = utc()
                begin = time.monotonic()
                p = subprocess.run(cmd, env=env, capture_output=True, check=False)
                seconds = time.monotonic() - begin
                meta.writerow(
                    dict(
                        row,
                        start_utc=t,
                        seconds=f"{seconds:.6f}",
                        returncode=p.returncode,
                        devices=env["CUDA_VISIBLE_DEVICES"],
                    )
                )
                m.flush()
                if p.returncode or any(b"host staged" not in x for x in p.stderr.splitlines()):
                    log.write(row["job"] + "\n" + p.stderr.decode(errors="replace"))
                    log.flush()
                counts = dict.fromkeys(FIELDS, 0)
                for line in p.stdout.splitlines(keepends=True):
                    kind = chr(line[0])
                    handles[kind].write(line[2:])
                    counts[kind] += 1
                require(
                    not p.returncode
                    and counts["F"] == 180 * len(traces)
                    and counts["R"] >= 5 * n
                    and counts["A"] > 0,
                    "resource error " + row["job"],
                )


def reduce_chunk(stem):
    m = pd.read_csv(str(stem) + ".jobs.csv", keep_default_na=False).set_index("job")
    arrays = {}
    for k, fields in FIELDS.items():
        x = pd.read_csv(str(stem) + "." + k + ".csv.gz")
        require(
            x.columns.tolist() == fields.split() and x.notna().all().all() and set(x.job) == set(m.index),
            f"{stem} incomplete {k}",
        )
        arrays[k] = x
    a, r, f = (arrays[k] for k in "ARF")
    require(m.index.is_unique and m.returncode.eq(0).all(), "job failures")
    require(
        f.ms.ge(0).all()
        and not f.duplicated(["job", "part", "frame"]).any()
        and f.frame.eq(f.groupby(["job", "part"]).cumcount()).all(),
        "invalid cold frames",
    )
    require(f[f.job.map(m.cards).eq(1)].wire.eq(0).all(), "single-device resource traffic")
    require(
        f.groupby("job").size().eq(m.kind.map({"isolated": 180, "history": 540})).all(), "resource lengths"
    )
    for part, key in enumerate(["first", "second", "third"]):
        g = f[f.part == part]
        require(
            g.trace.eq(g.job.map(m[key])).all() and g.groupby("job").size().eq(180).all(), "history trace"
        )
    require(not r.duplicated(["job", "part", "frame", "phase", "gpu"]).any(), "duplicate snapshots")
    for phase in ("context", "setup", "first", "released"):
        g = r[r.phase == phase]
        counts = g.groupby(["job", "part"]).size()
        require(
            counts.eq(counts.index.get_level_values("job").map(m.cards)).all()
            and len(counts) == (len(f) // 180 if phase == "first" else len(m)),
            "missing " + phase,
        )
    require(r[(r.phase == "released")][["live", "pinned_bytes"]].eq(0).all().all(), "unreleased allocation")
    require(
        (r.capacity >= r.slots).all() and r.required.eq(r.live - 16 * (r.capacity - r.slots)).all(),
        "slot accounting",
    )
    require((r.gpu >= 0).all() and r.gpu.lt(r.job.map(m.cards)).all(), "device outside mask")
    require((a.bytes > 0).all() and a.ms.ge(0).all(), "allocation logging")
    a["signed"] = np.where(a.allocate == 1, a.bytes, -a.bytes)
    dev = a[a.pinned == 0]
    pin = a[a.pinned == 1]
    require(
        dev.live.eq(dev.groupby(["job", "gpu"]).signed.cumsum()).all()
        and pin.pinned_bytes.eq(pin.groupby("job").signed.cumsum()).all(),
        "allocation mismatch",
    )
    # Do not add unrelated device peaks. Peak of the running sum is recorded
    # immediately after each malloc/free, including multi-device expansion.
    end = r[r.phase == "released"].set_index(["job", "gpu"])
    require(end.peak.eq(dev.groupby(["job", "gpu"]).live.max()).all(), "high-water mark")
    require(
        dev.groupby("job")
        .signed.cumsum()
        .groupby(dev.job)
        .max()
        .eq(end.simultaneous_peak.groupby(level="job").max())
        .all(),
        "peak sum",
    )
    snapshots = r[r.part >= 0].copy()
    xyz = ["job", "part", "gpu"]
    cards = snapshots.groupby(xyz, sort=False)[
        [
            "observed",
            "live",
            "required",
            "slots",
            "capacity",
            "model_bytes",
            "boxes",
            "csr",
            "scratch",
            "minimum",
            "prefix",
            "compact",
        ]
    ].max()
    cards = cards.join(
        end[["peak", "observed_peak", "simultaneous_peak", "pinned_peak"]], on=["job", "gpu"]
    )
    cards = cards.join(
        r[r.phase == "context"].set_index(["job", "gpu"]).observed.rename("context"), on=["job", "gpu"]
    )
    cards = cards.join(
        snapshots[snapshots.phase == "first"].set_index(xyz).capacity.rename("first_capacity")
    )
    cards = cards.join(snapshots.groupby(xyz).capacity.last().rename("last_capacity"))
    cards = cards.reset_index()
    require(cards.notna().all().all(), "missing memory measurement")
    # GPU first frame, cuts, and cold allocations are descriptive only.
    idx = ["job", "part", "trace"]
    first = f[f.frame == 0].set_index(idx)
    g = f.groupby(idx)
    seq = g.agg(
        total=("ms", "sum"),
        peak_ms=("ms", "max"),
        alloc_ms=("malloc_ms", "sum"),
        expansions=("grow", "sum"),
        traffic=("wire", "sum"),
    )
    seq["first_ms"] = first.ms
    seq["first_alloc_ms"] = first.malloc_ms
    seq["first_growth"] = f[f.grow == 1].groupby(idx).frame.min()
    seq["first_regrowth"] = f[(f.grow == 1) & (f.frame > 0)].groupby(idx).frame.min()
    seq["update_ms"] = f[f.event.str.startswith(("fixed", "mask"))].groupby(idx).ms.mean()
    seq["steady_ms"] = f[f.frame >= 150].groupby(idx).ms.mean()
    seq["context_ms"] = seq.index.get_level_values("job").map(
        r[r.phase == "context"].groupby("job").ms.first()
    )
    seq["setup_ms"] = seq.index.get_level_values("job").map(r[r.phase == "setup"].groupby("job").ms.first())
    totals = cards.groupby(["job", "part"]).agg(
        peak_gpu=("peak", "max"),
        process_gpu=("observed_peak", "max"),
        peak_sum=("simultaneous_peak", "max"),
        sum_highs=("peak", "sum"),
        pinned=("pinned_peak", "max"),
        retained=("capacity", "sum"),
        needed=("slots", "sum"),
        largest_gpu=("required", "max"),
    )
    totals["sampled_process_sum"] = (
        r.groupby(["job", "part", "phase", "frame"])["observed"].sum().groupby(level=[0, 1]).max()
    )
    return (
        seq.reset_index().join(totals, on=["job", "part"]).join(m, on="job"),
        cards.join(m[["source", "model", "method", "cards", "kind", "repeat"]], on="job"),
    )


def pilot(root, work, cells):
    p = root / "pilot" / "resources"
    p.mkdir()
    stem = p / "trial"
    run_chunk(
        work / "bin" / "cag_resource",
        {"REGIS": cells},
        work,
        root / "design",
        generate(root / "design", "pilot"),
        stem,
    )
    seq, cards = reduce_chunk(stem)
    seq.to_csv(p / "summary.csv", index=False)
    cards.to_csv(p / "cards.csv", index=False)
    print(seq.groupby("kind").seconds.describe())
    print(seq[seq.kind == "history"][["job", "trace", "first_growth", "retained", "needed", "first_ms"]])


if __name__ == "__main__":
    import sys

    pilot(*map(Path, sys.argv[1:]))
