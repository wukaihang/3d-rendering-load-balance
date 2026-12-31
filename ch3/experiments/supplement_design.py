"""Materialize the two four-GPU comparisons without modifying the archived renderer."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R


import csv
import gzip
import json
import shutil
import struct
import subprocess
from dataclasses import dataclass
from itertools import product

from plan_inputs import STATES, orders, write
from snapshot import CAMPAIGN, INDEX_SHA256, ROOT, entries, sha, source_map

METHODS = {
    "S1": ("V", "fullID", "tiles", "final"),
    "S2": ("PPLL", "PPLL-H", "list", "listH", "sorted", "sortedH"),
}
ROUNDS = {"S1": 8, "S2": 6}
COUNTS = (
    "F",
    "active",
    "pruned",
    "hidden",
    "found",
    "pruned_length",
    "hidden_length",
    "found_length",
    "inside",
    "eligible",
    "max_depth",
)
REDRAW = ("clusters", "fragments", "dirty_tiles")
SCANS = ("list", "listH", "sorted", "sortedH")
SLOTS = 1 << 24
# Device arithmetic and the host's camera projection must both match the original FP32 inputs.
FLAGS = ["-O3", "-std=c++17", "-arch=sm_89", "--fmad=false", "-Xcompiler=-ffp-contract=off", "-I."]
SOURCE = R("src/supplement")
ARCHIVE = CAMPAIGN / "design"
SCRIPTS = [
    Path(__file__),
    R("experiments/supplement.py"),
    R("analysis/supplement_tables.py"),
    R("experiments/plan_inputs.py"),
    R("experiments/snapshot.py"),
    R("experiments/sources.py"),
    R("tests/supplement.cpp"),
    SOURCE / "integration.patch",
]


def require(ok, message):
    if not ok:
        raise ValueError(f"Supplement: {message}")


@dataclass(frozen=True)
class Case:
    suite: str
    model: str
    trace: str
    zoom: int

    @property
    def block(self):
        return f"{self.suite}_{self.model}_{self.trace}"

    @property
    def stem(self):
        return f"{self.suite}_{self.model}"


def cases():
    redraw = [
        Case("S1", model, trace, 1)
        for model in ("REGIS", "DGM")
        for trace in ("slow", "medium", "rapid")
        if (model, trace) != ("DGM", "medium")
    ]
    tables = [
        Case("S2", model, f"p{zoom}{angle}", zoom)
        for model, zoom, angle in product(("REGIS", "G1"), (1, 4), "ab")
    ]
    return redraw + tables


def inventory(base):
    return {
        p.relative_to(base).as_posix(): sha(p)
        for p in sorted(base.rglob("*"))
        if p.is_file() and p.name != ".DS_Store"
    }


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def sealed_manifest(unit, member):
    """Verify the complete path from the archive index to one selected manifest."""
    root = CAMPAIGN / "SHA256SUMS"
    require(sha(root) == INDEX_SHA256, root)
    index = CAMPAIGN / unit / "checksums.sha256"
    require(sha(index) == entries(root)[index.relative_to(CAMPAIGN)], index)
    path = index.parent / member
    require(sha(path) == entries(index)[Path(member)], path)
    return entries(path)


def model_hashes():
    dutch = sealed_manifest("freeze", "models.sha256")
    swiss = sealed_manifest("windows", "G1/geometry.sha256")
    return {
        "REGIS": dutch[Path("cells.bin")],
        "DGM": dutch[Path("dgm/cells.bin")],
        "G1": swiss[Path("cells.bin")],
    }


def archived_rows(source, model, name, kind):
    with (ARCHIVE / "blocks.csv").open() as f:
        (block,) = (
            r["block"]
            for r in csv.DictReader(f)
            if (r["source"], r["model"], r["first"]) == (source, model, name)
        )
    path = CAMPAIGN / source / block / f"{block}.{kind}.csv.gz"
    checks = sealed_manifest(source, Path(block) / "checksums.sha256")
    require(sha(path) == checks[Path(path.name)], path)
    with gzip.open(path, "rt") as f:
        return block, [r for r in csv.DictReader(f) if r["trace"] == name]


def redraw_reference(c, reference):
    """E2 retained the same full and selective draws on all five S1 trajectories."""
    block, records = archived_rows("E2", c.model, c.trace, "audit")
    data = {
        (int(r["frame"]), int(r["gpu"]), r["method"]): r
        for r in records
        if r["cards"] == "4" and r["method"] in ("V", "final")
    }
    require(len(data) == 180 * 4 * 2, block)
    for i, g in product(range(180), range(4)):
        full, final = (data[i, g, m] for m in ("V", "final"))
        require(all(full[k] == final[k] for k in ("live", "changed")), (block, i, g))
        require(i % 60 or all(full[k] == final[k] for k in REDRAW), "view reset")
        reference.append(
            [
                c.block,
                block,
                i,
                g,
                full["live"],
                full["changed"],
                *(r[k] for r in (full, final) for k in REDRAW),
            ]
        )


def predicted_visits(c, cameras, reference):
    """Match the full FP32 camera and mask, never an approximate angle or phase."""
    name = f"newP{c.zoom}d90"
    block, records = archived_rows("E5", c.model, name, "input")
    _, audit = archived_rows("E5", c.model, name, "audit")
    states = {r["frame"]: tuple(list(r.values())[7:]) for r in records}
    visits, counts = {}, {}
    for r in audit:
        if r["cards"] != "4" or r["method"] not in SCANS:
            continue
        key = states[r["frame"]], int(r["gpu"])
        values = tuple(int(r[k]) for k in COUNTS)
        require(counts.setdefault(key, values) == values, "inconsistent candidate set")
        v = int(r["visits"])
        require(visits.setdefault((*key, r["method"]), v) == v, "inconsistent archived count")
    wanted = [tuple(row[2:]) for row in cameras]
    totals = [0] * len(SCANS)
    saved = peak = 0
    for i, state in enumerate(wanted):
        for g in range(4):
            fields = counts[state, g]
            row = [visits[state, g, m] for m in SCANS]
            skipped = fields[COUNTS.index("pruned_length")]
            require(0 <= min(row) <= max(row) == row[0] == fields[0] <= SLOTS, "capacity or count")
            require(row[0] - row[1] == row[2] - row[3] == skipped, "archived visit identity")
            reference.append([c.block, block, i, g, *fields, *row])
            totals = [a + b for a, b in zip(totals, row, strict=True)]
            saved += skipped
            peak = max(peak, fields[0])
    return [c.block, block, len(set(wanted)), peak, saved, *totals]


def camera_reference(c):
    """Recombine recorded camera words only. No timing observations enter the design."""
    source, name = ("E2", c.trace) if c.suite == "S1" else ("E5", f"newP{c.zoom}d1")
    block, records = archived_rows(source, c.model, name, "input")
    rows = [list(r.values())[5:] for r in records]
    require(len(rows) == 180, block)
    if source == "E5":
        view = rows[int(c.trace.endswith("b"))][2:14]
        prior = None
        for i, row in enumerate(rows):
            row[2:14] = view
            (d,) = struct.unpack("<f", struct.pack("<I", int(row[14])))
            if prior is not None:
                mask = row[15:] != rows[i - 1][15:]
                row[1] = ("mask" if mask else "fixed") + ("_retreat" if d < prior else "_other")
                require(d != prior or mask, "static edit")
            prior = d
    return rows


def design(out):
    out.mkdir()
    original = sealed_manifest("design", "SHA256SUMS")
    require(
        sha(ARCHIVE / "blocks.csv") == entries(ARCHIVE / "checksums.sha256")[Path("blocks.csv")],
        "block index",
    )
    save(out / "models.json", model_hashes())
    for suite, arms in METHODS.items():
        orders(out, suite, arms, [4], ROUNDS[suite])
    header = ["block", "suite", "model", "trace", "zoom", "frames", "rounds", "methods", "slots"]
    write(
        out / "blocks.csv",
        [header]
        + [
            [
                c.block,
                c.suite,
                c.model,
                c.trace,
                c.zoom,
                180,
                ROUNDS[c.suite],
                len(METHODS[c.suite]),
                SLOTS if c.suite == "S2" else 0,
            ]
            for c in cases()
        ],
    )
    predicted = [["block", "source", "states", "peak_slots", "skipped", *SCANS]]
    identity = ["block", "source", "frame", "gpu"]
    redraw = [[*identity, "live", "changed", *(m + "_" + k for m in ("V", "final") for k in REDRAW)]]
    queries = [[*identity, *COUNTS, *SCANS]]
    for stem in sorted({c.stem for c in cases()}):
        batch = [c for c in cases() if c.stem == stem]
        suite, model = stem.split("_")
        src = ARCHIVE / (("E2" if suite == "S1" else "E5") + "_" + model + ".trace.csv")
        require(sha(src) == original[Path(src.name)], src)
        with src.open() as stream:
            rows = list(csv.reader(stream))
        output = []
        for c in batch:
            cameras = camera_reference(c)
            write(out / (c.block + ".camera.csv"), cameras)
            if suite == "S2":
                predicted.append(predicted_visits(c, cameras, queries))
            else:
                redraw_reference(c, redraw)
            # E5 L=1 provides both P cameras and an identical edit sequence for every dwell.
            name = c.trace if suite == "S1" else f"newP{c.zoom}d1"
            seq = [r.copy() for r in rows if r[0] == name]
            require(len(seq) == 180, c)
            for i, row in enumerate(seq):
                require(len(row) == 13 and row[1:3] == ["W6", str(i)], (c, i))
                if suite == "S2":
                    row[0] = c.trace
                    row[3:7] = [
                        "0",
                        str(i),
                        "edit" if i else "new_view",
                        "114.25" if c.trace.endswith("a") else "277.75",
                    ]
                    require(row[7:9] == ["41.5", "1|2|0.2"] and row[10] == STATES[i // 5 % 6], c)
                else:
                    period = {"slow": 30, "medium": 5, "rapid": 1}[name]
                    require(
                        row[10] == STATES[i // period % 6] and row[5] == ("edit" if i % 60 else "new_view"),
                        (c, i),
                    )
            output.extend(seq)
        (out / (stem + ".cases.txt")).write_text("".join(f"{c.trace} {c.zoom} 180\n" for c in batch))
        write(out / (stem + ".trace.csv"), output)
    write(out / "expected_visits.csv", predicted)
    write(out / "S1_reference.csv", redraw)
    write(out / "S2_reference.csv", queries)


def frozen_inputs():
    for live, old in source_map().items():
        p = ROOT / live
        if p.suffix in {".hpp", ".cuh"} or p.name in {
            "whole.cu",
            "coord.cu",
            "cag_bench.cu",
            "cag_resource.cu",
        }:
            yield p, Path(old)


def stage(out):
    out.mkdir()
    frozen = sealed_manifest("freeze", "sources.sha256")
    for p, old in frozen_inputs():
        require(sha(p) == frozen[old], p)
        shutil.copyfile(p, out / p.name)
    for name in ("chain.hpp", "ppll.cuh"):
        shutil.copyfile(SOURCE / name, out / name)
    subprocess.run(["patch", "-s", "-F", "0", "-p1", "-i", SOURCE / "integration.patch"], cwd=out, check=True)


def check_cpu(out):
    exe = out / "check_cpu"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-I",
            out / "source",
            R("tests/supplement.cpp"),
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe, *(out / "design" / s for s in sorted({c.stem for c in cases()}))], check=True)
    exe.unlink()


def provenance(out):
    return {
        "source": inventory(out / "source"),
        "design": inventory(out / "design"),
        "scripts": {str(p.relative_to(ROOT)): sha(p) for p in SCRIPTS},
        "flags": FLAGS,
    }


def prepare(out):
    require(
        not out.exists() and not out.is_relative_to(R("results")),
        "use a fresh directory outside results/",
    )
    out.mkdir(parents=True)
    design(out / "design")
    stage(out / "source")
    check_cpu(out)
    save(out / "manifest.json", provenance(out))
    print("S1: 160 replays, S2: 288 replays. 80,640 timed frames plus 448 continuous runs.", flush=True)


def verify(out, live=True):
    expected = json.loads((out / "manifest.json").read_text())
    for name in ("source", "design"):
        require(inventory(out / name) == expected[name], f"changed {name}")
    if live:
        require(provenance(out) == expected, "implementation changed, prepare a new run")
        for name in ("chain.hpp", "ppll.cuh"):
            require(sha(SOURCE / name) == expected["source"][name], name)
    return sha(out / "manifest.json")
