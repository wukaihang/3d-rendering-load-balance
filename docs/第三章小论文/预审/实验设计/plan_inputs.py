"""Generate proposed inputs and ordering only. Does not build, run, or score a renderer.

Run from the root of the reviewed repository:
    python3 path/to/plan_inputs.py NEW_DIRECTORY
Requires Python 3.10+ and the original m4, query and unseen files. Python 3.12 used here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import Counter
from itertools import pairwise, product
from pathlib import Path

ROOT = Path("results/major")
CAMERAS = {"P": (114.25, 277.75, 41.5), "Q": (23.25, 196.75, 68.5)}
STATES = ["", "H1", "H1|F30", "H1|F30|F38", "F30|F38|M1", "M1"]
ARMS = ["V", "final", "finalC", "list", "listH", "sorted", "sortedH", "top4HC"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def write(path, lines):
    with path.open("x", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(lines)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def orders(out, key, methods, devices, nrounds):
    """Even-order Williams design. Balance within-round predecessors, not round boundaries."""
    arms = list(product(methods, devices))
    n = len(arms)
    require(n % 2 == 0 and nrounds % n == 0, key)
    first = [i // 2 + 1 if i % 2 else (-i // 2) % n for i in range(n)]
    count = Counter()
    adjacent = Counter()
    result = [["design", "round", "slot", "method", "cards"]]
    for r in range(nrounds):
        row = [(i + r) % n for i in first]
        require(sorted(row) == list(range(n)), "incomplete round")
        adjacent.update(pairwise(row))
        for j, i in enumerate(row):
            count[j, i] += 1
            result.append([key, r + 1, j + 1, *arms[i]])
    require(len(count) == n * n and set(count.values()) == {nrounds // n}, "position imbalance")
    require(
        len(adjacent) == n * (n - 1) and set(adjacent.values()) == {nrounds // n}, "predecessor imbalance"
    )
    write(out / (key + "_order.csv"), result)


def original(stem, inputs):
    cases = ROOT / (stem + ".cases.txt")
    traces = ROOT / (stem + ".trace.csv")
    for p in (cases, traces):
        inputs[p] = digest(p)
    with traces.open() as f:
        rows = list(csv.reader(f))
    for case in cases.read_text().splitlines():
        name, zoom, frames = case.split()
        sample = [r for r in rows if r[0] == name and r[1] == "W6"]
        require(len(sample) == int(frames) == 180, case)
        yield name, int(zoom), sample


def controls(out):
    # Only target quantiles. The model-specific h quantiles and layer IDs must be frozen separately.
    head = ["trace", "az", "el", "zoom", "alpha", "target_fraction_center", "mask", "frames"]
    matrix = [head]
    for az, alpha, q, mask in product(
        (213, 250), (-0.8, -0.02, 0.0, 0.02, 0.8), (0.25, 0.5, 0.75), ("none", "low", "high")
    ):
        matrix.append([f"e1_{len(matrix):03d}", az, 57, 4, alpha, q, mask, 180])
    require(len(matrix) == 91, "wrong E1 dimensions")
    write(out / "E1_targets.csv", matrix)
    write(
        out / "E1_phase.csv",
        [["frame", "fraction_offset", "mask_on_if_applicable"]]
        + [[i, 0.05 * math.sin(2 * math.pi * i / 60), i // 5 % 2] for i in range(180)],
    )


def resource_cases(out, inputs):
    """One fresh process per row. This is an inventory, not an execution order."""
    lookup = {(row[0], row[1], row[2]) for row in inputs}
    fresh = [["source", "model", "trace", "method", "cards", "repeat", "earliest"]]
    for exp, model, name, *_ in inputs:
        devices = (4,) if exp == "E3" else (1, 2, 4)
        gate = {"E2": "D03", "E3": "F01", "E5": "F01+F02"}[exp]
        for method, cards, rep in product(ARMS, devices, range(1, 4)):
            fresh.append([exp, model, name, method, cards, rep, gate])
    counts = Counter(row[0] for row in fresh[1:])
    require(counts == {"E2": 1224, "E3": 768, "E5": 5184}, "incomplete process inventory")
    write(out / "E4_isolated.csv", fresh)

    history = [["source", "model", "first", "second", "third", "method", "cards", "repeat", "earliest"]]
    for az, pattern in product((213, 250), ((1, 4, 1), (4, 1, 4))):
        traces = [f"s{zoom}d180v{az}" for zoom in pattern]
        require(all(("E2", "REGIS", t) in lookup for t in traces), "missing resource trace")
        for method, cards, rep in product(ARMS, (1, 2, 4), range(1, 4)):
            history.append(["E2", "REGIS", *traces, method, cards, rep, "D03"])
    require(len(history) == 289, "incomplete resource history")
    write(out / "E4_history.csv", history)


def generate(out):
    inputs = {}
    history = set()
    for p in sorted(set(Path("results").rglob("*trace*.csv")) | {Path("results/revision/tiles/cold.csv")}):
        with p.open() as f:
            for row in csv.reader(f):
                if len(row) >= 10 and row[1] in ("W5", "W6"):
                    history.add((float(row[6]), float(row[7])))
    require(history, "run from repository root")
    for a, b, e in CAMERAS.values():
        require(not {(a, e), (b, e)} & history, "proposed view already in historical trace")
    out.mkdir(parents=True, exist_ok=False)
    controls(out)
    orders(out, "E1", ["list", "listH", "sorted", "sortedH"], [4], 8)
    orders(out, "E2_E5", ARMS, [1, 2, 4], 24)
    orders(out, "E3", ARMS, [4], 8)
    manifest = [["experiment", "model", "trace", "zoom", "L", "frames", "views", "role", "order"]]
    pending = {}

    def add(exp, model, name, zoom, dwell, seq, role):
        require(len(seq) == 180, name)
        require(
            all(len(row) == 13 and row[1] == "W6" and int(row[2]) == i for i, row in enumerate(seq)), name
        )
        switches = [i for i, row in enumerate(seq) if row[5] in ("new_view", "anchor")]
        require(switches == list(range(0, 180, dwell)), name)
        if exp == "E5":
            require(sorted(Counter(row[6] for row in seq).values()) == [90, 90], name)
        order = "E3_order.csv" if exp == "E3" else "E2_E5_order.csv"
        manifest.append([exp, model, name, zoom, dwell, len(seq), len(switches), role, order])
        cases, traces = pending.setdefault(exp + "_" + model, ([], []))
        cases.append(f"{name} {zoom} {len(seq)}")
        traces.extend([[name, *r[1:]] for r in seq])

    for model, tag in [("REGIS", "fresh"), ("DGM", "cross")]:
        for name, zoom, seq in original("m4/control_" + tag, inputs):
            add("E2", model, name, zoom, 60, seq, "original")
    for name, zoom, seq in original("query/hd", inputs):
        L = int(name.split("d")[1])
        for start in (213, 250):
            lines = [r.copy() for r in seq]
            if start == 250:
                for r in lines:
                    r[6] = {"213": "250", "250": "213"}[r[6]]
            for i, row in enumerate(lines):
                require(int(row[6]) == ((start, 463 - start)[i // L % 2]), name)
            add("E2", "REGIS", f"{name}v{start}", zoom, L, lines, "train" if L != 15 else "residual")
    for name, zoom, seq in original("unseen/height", inputs):
        add("E3", "REGIS", name, zoom, int(name.split("d")[1]), seq, "retrospective")
    for model, label, zoom, L in product(("REGIS", "G1", "G2"), CAMERAS, (1, 4), (1, 5, 10, 15, 30, 90)):
        name = f"new{label}{zoom}d{L}"
        a, b, el = CAMERAS[label]
        seq = []
        for i in range(180):
            v = i // L
            r = 0.59 + 0.23 * math.sin(2 * math.pi * (i + 11) / 60)
            seq.append(
                [
                    name,
                    "W6",
                    i,
                    v,
                    i % L,
                    "edit" if i % L else "new_view",
                    (a, b)[v % 2],
                    el,
                    "1|2|0.2",
                    r,
                    STATES[i // 5 % 6],
                    0,
                    0,
                ]
            )
        add("E5", model, name, zoom, L, seq, "proposed_holdout")
    require(Counter(x[0] for x in manifest[1:]) == {"E2": 17, "E3": 32, "E5": 72}, "incomplete design")
    require(len({tuple(x[:3]) for x in manifest[1:]}) == len(manifest) - 1, "duplicate case")
    write(out / "conditions.csv", manifest)
    resource_cases(out, manifest[1:])
    for stem, (cases, traces) in pending.items():
        (out / (stem + ".cases.txt")).write_text("\n".join(cases) + "\n", encoding="utf-8")
        write(out / (stem + ".trace.csv"), traces)
    (out / "source_inputs.sha256").write_text("".join(f"{s}  {p}\n" for p, s in sorted(inputs.items())))
    (out / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir())))
    print("E1 90 targets, E2 17, E3 32, E5 72 traces. Order balance passed.")
    print("E4 process inventory: 7176 isolated and 288 capacity histories, excluding extra stress cases.")
    print("Checked", len(history), "historical camera pairs. Input design only, no GPU results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
