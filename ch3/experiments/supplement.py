"""Local preparation, four-GPU pilot, measurement and offline checks for chapter 3."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R


import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime

from supplement_design import (
    FLAGS,
    METHODS,
    ROOT,
    ROUNDS,
    SLOTS,
    cases,
    inventory,
    model_hashes,
    prepare,
    require,
    save,
    sha,
    verify,
)

sys.path.insert(0, str(R("analysis")))
from supplement_tables import (
    manuscript_tables,
    read,
    summarize,
    verify_block,
    verify_memory,
)


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def utc():
    return datetime.now(UTC).isoformat()


def load(path):
    return json.loads(path.read_text())


def fresh(parent, name):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{name}-", dir=parent))


def finish(tmp, dest, identity):
    save(tmp / "complete.json", {"identity": identity, "files": inventory(tmp)})
    tmp.rename(dest)


def completed(dest, identity):
    if not dest.exists():
        return False
    saved = load(dest / "complete.json")
    actual = inventory(dest)
    del actual["complete.json"]
    require(saved == {"identity": identity, "files": actual}, f"changed or mixed block {dest}")
    return True


def check_inputs(bench, design):
    """Run the actual CUDA executable's host-side parser without creating a GPU context."""
    for c in cases():
        expected = read(design / (c.block + ".camera.csv"))
        groups = sorted({int(x) for r in expected for x in r[-3:]} - {0})
        require(len(groups) == 4, "incomplete mask mapping")
        text = output(
            bench,
            "check-input",
            design / (c.suite + "_order.csv"),
            design / (c.stem + ".trace.csv"),
            c.trace,
            str(c.zoom),
            *map(str, groups),
        )
        require(list(csv.reader(text.splitlines())) == expected, f"FP32 camera mismatch: {c.block}")
    print("CUDA host parser: 13 rotations and 2,340 camera records verified.", flush=True)


def compile_cuda(out):
    manifest = verify(out)
    dest = out / "bin"
    if not completed(dest, manifest):
        tmp = fresh(out, "compile")
        with (tmp / "compile.log").open("w") as log:
            print(output("nvcc", "--version"), output("c++", "--version"), file=log, flush=True)
            for name in ("cag_bench", "cag_resource"):
                cmd = ["nvcc", *FLAGS, name + ".cu", "-o", tmp / name]
                print(*cmd, file=log, flush=True)
                subprocess.run(cmd, cwd=out / "source", stdout=log, stderr=subprocess.STDOUT, check=True)
        check_inputs(tmp / "cag_bench", out / "design")
        finish(tmp, dest, manifest)
    print(f"Verified CUDA executables in {dest}", flush=True)
    return sha(dest / "complete.json")


def hardware(ids):
    fields = "index,name,uuid,pci.bus_id,memory.total,driver_version"
    lines = output("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
    cards = {r[0]: r for r in csv.reader(lines.splitlines(), skipinitialspace=True)}
    indices = ids.split(",")
    require(
        len(set(indices)) == len(indices) == 4 and set(indices) <= set(cards), "four GPU indices required"
    )
    selected = [cards[i] for i in indices]
    uuids = [r[2] for r in selected]
    require(len(set(uuids)) == 4, "four distinct GPUs required")
    return {
        "host": platform.node(),
        "cpu": output("lscpu"),
        "python": platform.python_version(),
        "devices": selected,
        "topology": output("nvidia-smi", "topo", "-m"),
        "mask": ",".join(uuids),
    }


def idle(mask):
    apps = output("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader")
    busy = [s for s in apps.splitlines() if s.split(",")[0] in mask.split(",")]
    require(not busy, f"other compute workloads on measured cards: {busy}")


def telemetry(dest):
    fields = "timestamp,uuid,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,memory.used,utilization.gpu"
    dest.write_text(output("nvidia-smi", "--query-gpu=" + fields, "--format=csv") + "\n")


def geometry(models, g1, selected):
    paths = {}
    hashes = model_hashes()
    for model in sorted({c.model for c in selected}):
        if model == "G1":
            require(g1 is not None, "S2 requires --g1 pointing to the exported G1 directory")
            path = g1 / "cells.bin"
        else:
            rel = Path("cells.bin" if model == "REGIS" else "dgm/cells.bin")
            path = models / rel
        require(path.is_file() and sha(path) == hashes[model], f"wrong geometry: {path}")
        paths[model] = path.resolve()
    return paths


def selection(suite, pilot):
    picked = [c for c in cases() if suite in ("all", c.suite)]
    if pilot:
        picked = [c for c in picked if c.trace in ("rapid", "p4b")]
    return picked


def command(out, c, cells, tmp, host, pilot):
    d = out / "design"
    return [
        out / "bin/cag_bench",
        cells,
        d / (c.stem + ".trace.csv"),
        d / (c.stem + ".cases.txt"),
        d / (c.suite + "_order.csv"),
        tmp / "run",
        c.suite,
        host,
        c.model,
        c.block,
        str(SLOTS if c.suite == "S2" else 0),
        str(1 if pilot else ROUNDS[c.suite]),
        c.trace,
    ]


def process(cmd, env, tmp, name):
    save(tmp / (name + ".command.json"), list(map(str, cmd)))
    with (tmp / (name + ".csv")).open("w") as dst, (tmp / (name + ".log")).open("w") as log:
        subprocess.run(cmd, env=env, stdout=dst, stderr=log, check=True)


def memory_jobs(c, pilot):
    for repeat in range(1, 2 if pilot else 4):
        for method in METHODS["S2"]:
            yield f"{c.block}_{method}_{repeat}", method, repeat


def memory_command(out, c, cells, cache, job, method):
    d = out / "design"
    return [
        out / "bin/cag_resource",
        cells,
        cache,
        d / (c.stem + ".trace.csv"),
        d / (c.stem + ".cases.txt"),
        method,
        "4",
        job,
        c.trace,
    ]


def measure(out, args):
    pilot = args.action == "pilot"
    selected = selection(args.suite, pilot)
    paths = geometry(args.models, args.g1, selected)
    require(load(out / "design/models.json") == model_hashes(), "changed model manifest")
    binary = compile_cuda(out)
    hw = hardware(args.devices)
    env = dict(
        os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=hw["mask"], PARALLEL_LISTS="1"
    )
    for key in ("DETAILS", "LIST_DIAG", "PREFIX_DIAG", "MAPS", "SNAPSHOT"):
        env.pop(key, None)
    root = out / args.action
    root.mkdir(exist_ok=True)
    info = root / "platform.json"
    if info.exists():
        old = load(info)
        require(
            all(old[k] == hw[k] for k in ("host", "devices", "mask", "topology")) and old["binary"] == binary,
            "changed GPU platform or build",
        )
    else:
        save(info, dict(hw, binary=binary, started=utc()))
    identity = sha(info)
    host = hw["host"]
    idle(hw["mask"])
    checked = {}
    for c in selected:
        dest = root / c.block
        if not completed(dest, identity):
            print(args.action, c.block, flush=True)
            idle(hw["mask"])
            tmp = fresh(root, c.block)
            telemetry(tmp / "before.csv")
            process(command(out, c, paths[c.model], tmp, host, pilot), env, tmp, "bench")
            telemetry(tmp / "after.csv")
            checked[c] = verify_block(tmp, out / "design", c, host, pilot)
            finish(tmp, dest, identity)
        else:
            checked[c] = verify_block(dest, out / "design", c, host, pilot)
    # Keep fully isolated allocation probes out of the timing sequence.
    cache = {}
    for c in selected:
        if c.suite != "S2":
            continue
        dest = root / (c.block + "_memory")
        if completed(dest, identity):
            continue
        print(args.action, c.block, "isolated memory", flush=True)
        idle(hw["mask"])
        tmp = fresh(root, dest.name)
        if c.model not in cache:
            prefix = out / "cache" / c.model
            prefix.parent.mkdir(exist_ok=True)
            subprocess.run([out / "bin/cag_resource", "prepare", paths[c.model], prefix], env=env, check=True)
            cache[c.model] = prefix
        rounds, work = checked[c]
        wire = {r["method"]: r["wire_bytes"] for r in rounds}
        for job, method, repeat in memory_jobs(c, pilot):
            process(memory_command(out, c, paths[c.model], cache[c.model], job, method), env, tmp, job)
            verify_memory(
                tmp / (job + ".csv"), job, c, method, repeat, out / "design", wire[method], work[method]
            )
        finish(tmp, dest, identity)
    if pilot:
        print("Pilot passed. Pilot timings are excluded from formal reports.")
    else:
        report(out, args.suite)


def report(out, suite):
    root, design = out / "measure", out / "design"
    manifest = verify(out)
    info = root / "platform.json"
    hw, identity = load(info), sha(info)
    require(
        completed(out / "bin", manifest) and sha(out / "bin/complete.json") == hw["binary"],
        "build identity",
    )
    tables = defaultdict(list)
    for c in selection(suite, False):
        require(completed(root / c.block, identity), c.block)
        rounds, work = verify_block(root / c.block, design, c, hw["host"])
        methods, pairs, deltas = summarize(c, rounds, work)
        if c.suite == "S2":
            dest = root / (c.block + "_memory")
            require(completed(dest, identity), dest)
            wire = {r["method"]: r["wire_bytes"] for r in rounds}
            for job, method, repeat in memory_jobs(c, False):
                tables["memory"].extend(
                    verify_memory(
                        dest / (job + ".csv"), job, c, method, repeat, design, wire[method], work[method]
                    )
                )
        for row in methods:
            measured = [x for x in tables["memory"] if x["block"] == c.block and x["method"] == row["method"]]
            row["max_device_bytes"] = max((x["peak_device_bytes"] for x in measured), default="NA")
        for key, rows in zip(
            ("rounds", "methods", "pairs", "paired_rounds"), (rounds, methods, pairs, deltas)
        ):
            tables[key].extend(rows)
    dest = out / ("summary_" + suite)
    tmp = fresh(out, dest.name)
    (tmp / "补充实验表.md").write_text(manuscript_tables(tables))
    for name, rows in tables.items():
        if rows:
            with (tmp / (name + ".csv")).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    if completed(dest, identity):
        require(load(dest / "complete.json")["files"] == inventory(tmp), "summary differs")
        shutil.rmtree(tmp)
    else:
        finish(tmp, dest, identity)
    print(f"Verified {len(tables['rounds'])} paired-design runs. Summary: {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    check = tasks.add_parser("check", help="prepare in a temporary directory, CPU only")
    check.add_argument("--models", type=Path, help="optionally verify exported Dutch models")
    check.add_argument("--g1", type=Path, help="also verify the G1 model")
    check.add_argument("--suite", choices=["all", "S1", "S2"], default="all")
    for name in ("prepare", "compile", "pilot", "measure", "report"):
        p = tasks.add_parser(name)
        p.add_argument("out", type=Path)
        if name in ("pilot", "measure", "report"):
            p.add_argument("--suite", choices=["all", "S1", "S2"], default="all")
        if name in ("pilot", "measure"):
            p.add_argument("--models", type=Path, required=True, help="directory exported by models.sh")
            p.add_argument("--g1", type=Path, help="directory containing G1 cells.bin")
            p.add_argument("--devices", default="0,1,2,3", help="nvidia-smi indices in root-first order")
    args = parser.parse_args()
    if args.action == "check":
        if args.models or args.g1:
            require(args.models, "--models is required for geometry verification")
            paths = geometry(args.models, args.g1, selection(args.suite, False))
            print("Verified geometry:", ", ".join(sorted(paths)), flush=True)
        with tempfile.TemporaryDirectory() as work:
            prepare(Path(work) / "trial")
        return
    out = args.out.resolve()
    if args.action == "prepare":
        prepare(out)
    elif args.action == "report":
        report(out, args.suite)
    else:
        if not out.exists():
            prepare(out)
        if args.action == "compile":
            compile_cuda(out)
        else:
            measure(out, args)


if __name__ == "__main__":
    main()
