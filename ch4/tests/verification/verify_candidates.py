"""Measure and verify single-pass, per-threshold and simple candidate builders."""

import argparse
import csv
import io
import json
import math
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "verification"))

from run_ranges import FLAGS, MODELS, VIEWS, group, merge
from verify_cover import DATA, EVENTS, GRID, SCENE, budgets
from verify_ranges import HERE, ROOT, digest, grouped, require, storage

TRACE = ROOT / "ch3/results/validation/design/E5_REGIS.trace.csv"
SOURCE = HERE / "candidate_control.cu"
METHODS = ["exact", "top4", "simple"]


def inputs():
    with (HERE.parent / "model-library-31/models.csv").open() as f:
        hashes = {r["model"]: r["sha256"] for r in csv.DictReader(f)}
    sources = [SOURCE, HERE / "range_core.cuh", TRACE, EVENTS, HERE / "run_ranges.py"]
    for folder in ("clipping", "renderer"):
        sources.extend(sorted((ROOT / "ch3/src" / folder).glob("*.cu*")))
        sources.extend(sorted((ROOT / "ch3/src" / folder).glob("*.hpp")))
    return {
        "models": {model: hashes[model] for model in MODELS},
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "flags": FLAGS,
    }


def run(out, paths):
    require(not out.exists(), "use a new measurement folder")
    info = inputs()
    for model, path in zip(MODELS, paths, strict=True):
        require(digest(path) == info["models"][model], model)
    info["compiler"] = subprocess.check_output(["nvcc", "--version"], text=True)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        binary = work / "candidate-control"
        subprocess.run(
            ["nvcc", *FLAGS, SOURCE, "-o", binary], cwd=ROOT / "ch3", check=True
        )
        info["binary"] = digest(binary)
        info["cards"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        cards = list(csv.reader(info["cards"].splitlines()))
        require(
            len(cards) == 4 and all(int(c[2]) < 100 for c in cards), "four idle cards"
        )
        info["audits"] = {}
        for model, path in zip(MODELS, paths, strict=True):
            folder = work / model
            folder.mkdir()
            log = io.StringIO()
            group(
                [[binary, path, TRACE, view, folder / f"{view}.csv"] for view in VIEWS],
                log,
            )
            info["audits"][model] = log.getvalue().splitlines()
            print(model, log.getvalue(), flush=True)
        out.mkdir(parents=True)
        merge("*.csv", work, out / "candidates.csv")
        merge("*.csv.order", work, out / "order.csv")
        info["height_order"] = digest(out / "order.csv")
        info["records"] = digest(out / "candidates.csv")
        (out / "candidates.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n"
        )


def check_order(scene, rows, split):
    require(len(rows) == 1, (scene, "orders"))
    row = rows[0]
    with TRACE.open() as f:
        (frame,) = (
            r for r in csv.reader(f) if r[:3] == [f"new{scene[1]}d90", "W6", scene[2]]
        )
    az, el = map(math.radians, map(float, frame[6:8]))
    normal = [float(t) for t in frame[8].split("|")]
    eye = (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
    dot = sum(a * b for a, b in zip(normal, eye, strict=True)) / math.hypot(*normal)
    require(
        abs(dot - float(row["alignment"])) < 1e-6 and int(row["cut"]) == split,
        "geometry",
    )
    pairs, rev, ties, hits, exceptions, affected = (
        int(row[k])
        for k in ("pairs", "reversed", "ties", "on_cut", "exceptional", "affected")
    )
    require(0 <= rev + ties <= pairs and min(rev, ties, hits) >= 0, "height order")
    require(0 <= affected <= exceptions <= 1920 * 1080, "exception pixels")
    require(exceptions <= (rev + ties + hits if dot > 0 else rev), "exception types")


def verify(out):
    info = json.loads((out / "candidates.json").read_text())
    for name, value in inputs().items():
        require(info[name] == value, name)
    require(digest(out / "candidates.csv") == info["records"], "candidate records")
    require(digest(out / "order.csv") == info["height_order"], "order records")
    for model in MODELS:
        expected = []
        for g, view in enumerate(VIEWS):
            for begin in (0, 90):
                prefix = f"{g} " if begin == 0 else ""
                expected.append(
                    f"{prefix}{view} {begin} images=540 wide=2 mismatches=0"
                )
        require(info["audits"][model] == expected, (model, "pixel check"))
    data = grouped(out / "candidates.csv", SCENE)
    orders = grouped(out / "order.csv", SCENE)
    events = grouped(EVENTS, SCENE)
    require(
        orders.keys()
        == data.keys()
        == events.keys()
        == set(product(MODELS, VIEWS, ("0", "90"))),
        "scenes",
    )
    elapsed = defaultdict(list)
    for scene, rows in sorted(data.items()):
        cost = budgets(events[scene])
        exact = cost["exact"]
        split = min(range(1, GRID), key=lambda j: max(exact[0, j], exact[j, GRID]))
        check_order(scene, orders[scene], split)
        spans = [(0, GRID), (0, split), (split, GRID)]
        samples = {}
        for row in rows:
            span = (int(row["left"]), int(row["right"]))
            method, rep = row["method"], int(row["round"])
            key = (span, method, rep)
            require(key not in samples and span in spans and method in METHODS, key)
            require(
                0 <= rep < 5 and int(row["raw"]) == int(events[scene][0]["raw"]), "run"
            )
            expected = cost["simple"] if method == "simple" else exact
            require(storage(int(row["kept"])) == expected[span], "candidate size")
            probes = int(row["probes"])
            if method == "top4":
                require(
                    1920 * 1080 <= probes <= 1920 * 1080 + int(row["raw"]), "thresholds"
                )
            else:
                require(probes == 0, "unexpected probes")
            for name in ("build_ms", "query_ms"):
                value = float(row[name])
                require(math.isfinite(value) and value >= 0, name)
            require(float(row["build_ms"]) > 0, "build timer")
            require((float(row["query_ms"]) > 0) == (int(row["frames"]) > 0), "queries")
            samples[key] = row
        require(
            set(samples) == set(product(spans, METHODS, range(5))), "paired controls"
        )
        # The first timed arm rotates. Use the exact builder for the common
        # prefix-scan workspace and charge the enumeration flags separately.
        workspace = int(samples[spans[0], "exact", 0]["workspace_bytes"])
        require(workspace >= 4 * (1920 * 1080 + 1) + 8, "workspace")
        for (span, method, rep), row in samples.items():
            extra = int(row["raw"]) if method == "top4" else 0
            require(
                int(row["workspace_bytes"]) == workspace + extra, "workspace accounting"
            )
            require(row["frames"] == samples[span, "exact", 0]["frames"], "input count")
            require(row["probes"] == samples[span, method, 0]["probes"], "probe count")
        for section, regions in (("full", spans[:1]), ("split", spans[1:])):
            require(
                sum(int(samples[s, "exact", 0]["frames"]) for s in regions) == 90,
                "frames",
            )
            for method in METHODS:
                for metric in ("build_ms", "query_ms"):
                    value = median(
                        sum(float(samples[s, method, r][metric]) for s in regions)
                        for r in range(5)
                    )
                    elapsed[section, method, metric].append(value)
    print(
        "Candidate checks:",
        len(data),
        "views,",
        540 * len(data),
        "ordinary and",
        2 * len(data),
        "wide-mask images",
    )
    for key, values in elapsed.items():
        print(
            *key,
            "min, median, max",
            *(round(x, 5) for x in (min(values), median(values), max(values))),
        )
    for section in ("full", "split"):
        ratio = [
            b / a
            for a, b in zip(
                elapsed[section, "exact", "build_ms"],
                elapsed[section, "top4", "build_ms"],
                strict=True,
            )
        ]
        print(
            section,
            "top4 / exact",
            *(round(x, 4) for x in (min(ratio), median(ratio), max(ratio))),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=DATA)
    cli.add_argument(
        "--inputs",
        type=Path,
        nargs=2,
        metavar=("REGIS", "G_08_01"),
        help="run a new four-GPU measurement with these two files",
    )
    args = cli.parse_args()
    if args.inputs:
        run(args.folder, args.inputs)
    verify(args.folder)
