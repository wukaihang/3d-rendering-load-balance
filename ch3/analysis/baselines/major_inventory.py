"""Count distinct input paths, transitions, validation records, and audit records.

Use the application input after the deterministic hidden-layer mapping. Ignore
the trace name, repeat index, GPU count, packet format, physical ordering, and
frame position. Include model, resolution, zoom and camera. Merge FP32-equivalent
thresholds and normals. Count both self-pairs and actual changes, never invent a
transition between two sequences or before the first image.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse, csv
from collections import defaultdict
import numpy as np
import pandas as pd
from major_stats import save

BASE = Path(R("results/baselines"))
R = BASE / "revision"
C = BASE / "coord"
M = BASE / "major"


def sources():
    for line in (C / "plan.txt").read_text().splitlines():
        tag, model, cases, *_ = line.split()
        yield (
            "original",
            "coord/" + tag,
            C / tag,
            C / (cases + ".txt"),
            C / "trace.csv",
            model == "dgm",
        )
    for tag in [
        "regis",
        "dgm",
        "balance",
        "dwell",
        "row",
        "layer",
        "two",
        "one",
        "parallel/parallel",
        "tiles/tiles",
        "tiles/cold",
    ]:
        f = R / tag
        trace = f.parent / "trace.csv"
        if tag in ("regis", "dgm"):
            cases = C / ("fresh.txt" if tag == "regis" else "cross.txt")
            trace = C / "trace.csv"
        elif "/" in tag:
            cases = f.parent / "cases.txt"
            if tag == "tiles/cold":
                trace = f.with_suffix(".csv")
                cases = f.with_suffix(".txt")
        elif tag in ("balance", "dwell"):
            cases = f.with_suffix(".txt")
        else:
            cases = R / "space.txt"
        yield "historical", tag, f, cases, trace, tag == "dgm"
    for folder in [
        "m4",
        "m2",
        "m5",
        "m6",
        "m8",
        "transfer",
        "direct",
        "sens",
        "arch",
        "top",
        "policy",
        "isolate",
        "bounds",
        "geo",
        "height",
        "unseen",
        "normals",
        "query",
        "query4k",
        "geoquery",
        "georepeat",
        "geoseq",
    ]:
        if not (M / folder / "checksums.sha256").exists():
            continue
        for line in (M / folder / "plan.txt").read_text().splitlines():
            tag, model, *_ = line.split()
            f = M / folder / tag
            yield (
                "major",
                folder + "/" + tag,
                f,
                f.with_suffix(".cases.txt"),
                f.with_suffix(".trace.csv"),
                "geo"
                if folder in ("geo", "geoquery", "georepeat", "geoseq")
                else model == "dgm/cells.bin",
            )


def state(r, dgm, zoom, height):
    f = np.float32
    n = np.array(r[8].split("|"), dtype=np.float32)
    n *= f(1) / np.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
    extent = (abs(n[0]) * f(140000) + abs(n[1]) * f(162500) + abs(n[2]) * f(1300)) / f(
        220000
    )
    frac = float(r[9])
    threshold = f(2 if frac >= 1 else (2 * frac - 1) * float(extent))
    groups = {"H1": 1, "F747": 1, "F30": 2, "F936": 2, "F387": 2, "F38": 3}
    hidden = tuple(sorted({groups.get(g, 4) for g in r[10].split("|") if g}))
    return (dgm, zoom, height, float(r[6]), float(r[7]), tuple(n), threshold, hidden)


class Inventory:
    def __init__(self):
        self.trajectories = set()
        self.transitions = set()
        self.states = set()
        self.frames = self.records = self.audited = self.gpu_records = 0

    def add(self, seq):
        self.trajectories.add(seq)
        self.states.update(seq)
        self.transitions.update(zip(seq, seq[1:]))
        self.frames += len(seq)

    def row(self, name):
        changes = sum(u != v for u, v in self.transitions)
        return dict(
            batch=name,
            paths=len(self.trajectories),
            states=len(self.states),
            transitions=len(self.transitions),
            changes=changes,
            static_pairs=len(self.transitions) - changes,
            script_frames=self.frames,
            frame_records=self.records,
            audited_method_frames=self.audited,
            gpu_audit_rows=self.gpu_records,
        )


def compute(out):
    out.mkdir(parents=True, exist_ok=True)
    total = defaultdict(Inventory)
    rows = []
    for group, tag, f, cases, trace, dgm in sources():
        all_states = defaultdict(list)
        specs = {
            s[0]: (int(s[1]), int(s[2]))
            for s in map(str.split, cases.read_text().splitlines())
            if s
        }
        for r in csv.reader(trace.open()):
            if len(r) < 11 or r[0] not in specs or r[1] != "W6":
                continue
            zoom, length = specs[r[0]]
            if len(all_states[r[0]]) >= length:
                continue
            assert int(r[2]) == len(all_states[r[0]])
            all_states[r[0]].append(
                state(r, dgm, zoom, 2160 if tag.endswith("/uhd") else 1080)
            )
        batch = Inventory()
        buckets = [total[group], total["all_records"], batch]
        if group != "original":
            buckets.append(total["combined"])
        raw = pd.read_csv(f.with_suffix(".csv.gz"))
        assert raw.wrong.eq(0).all() and (
            "mask_errors" not in raw or raw.mask_errors.eq(0).all()
        )
        idx = ["trace", "method", "frame"]
        assert set(specs) == set(raw.trace) == set(all_states)
        for t, (_, length) in specs.items():
            seq = tuple(all_states[t])
            assert len(seq) == length
            for z in buckets:
                z.add(seq)
        if group == "original":
            # The earliest record series contains frame checks but no per-GPU audit tables.
            for z in buckets:
                z.records += len(raw)
            rows.append(batch.row(tag))
            continue
        audit = pd.read_csv(f.with_suffix(".audit.gz"))
        assert not audit.duplicated(idx + ["gpu"]).any()
        expected = raw[(raw["round"] == 0) & raw.phase.ne("same")].set_index(idx)
        measured = audit[audit.set_index(idx).index.isin(expected.index)]
        records = measured.groupby(idx).size()
        assert records.index.sort_values().equals(expected.index.sort_values())
        for z in buckets:
            z.records += len(raw)
            z.audited += len(records)
            z.gpu_records += len(measured)
        rows.append(batch.row(tag))
    assert total["historical"].records == 317107
    for name in ("original", "historical", "major", "combined", "all_records"):
        row = total[name].row(name)
        print(row)
        rows.append(row)
    save(pd.DataFrame(rows), out / "inputs.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=M / "derived")
    compute(ap.parse_args().out)
