"""Campaign launcher. Compile a sealed copy, resume by complete blocks, gate E5 on F01."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess as sub
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from cag_policy import fit, require
from cag_reduce import summarize_block
from cag_resource import generate, reduce_chunk, run_chunk, utc

DOC = Path("docs/第三章小论文/预审")
FLAGS = ["-O3", "-std=c++17", "-arch=sm_89", "--fmad=false", "-Isrc/renderer", "-Isrc/reset"]
BINARIES = ["cag_bench", "cag_resource", "cag_quantiles"]
SLOTS = 67108864
ROUNDS = {"E1": 8, "E2": 24, "E3": 8, "E5": 24}
EXPECTED = {"E1": 2880, "E2": 9792, "E3": 2048, "E5": 41472}
TELEMETRY = "timestamp,index,pci.bus_id,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,memory.used,utilization.gpu"
DEVICES = "index,name,pci.bus_id,uuid,memory.total,driver_version"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(base, files, dest):
    dest.write_text("".join(f"{digest(p)}  {p.relative_to(base)}\n" for p in sorted(files)))


def seal(folder):
    p = folder / "checksums.sha256"
    require(not p.exists(), "already sealed " + str(folder))
    manifest(folder, [f for f in folder.rglob("*") if f.is_file()], p)


def verify(root, filename="checksums.sha256"):
    entries = (root / filename).read_text().splitlines()
    require(bool(entries), "empty inventory")
    for line in entries:
        key, rel = line.split("  ", 1)
        require(digest(root / rel) == key, "changed: " + str(root / rel))


def save_json(file, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def export(x, file):
    # Stable gzip metadata for deterministic CPU rebuilding.
    if str(file).endswith(".gz"):
        with gzip.GzipFile(file, "wb", compresslevel=3, mtime=0) as h:
            x.to_csv(h, index=False, float_format="%.15g")
    else:
        x.to_csv(file, index=False, float_format="%.15g")


def exec_text(*cmd):
    return sub.check_output(cmd, text=True)


def topology():
    return exec_text("nvidia-smi", "--query-gpu=" + DEVICES, "--format=csv")


def devices(folder):
    (folder / "devices.csv").write_text(topology())
    (folder / "topology.txt").write_text(exec_text("nvidia-smi", "topo", "-m"))
    (folder / "cpu.txt").write_text(exec_text("lscpu"))
    (folder / "compilers.txt").write_text(exec_text("nvcc", "--version") + exec_text("g++", "--version"))
    (folder / "flags.txt").write_text(" ".join(FLAGS) + "\n")


def applications():
    return exec_text(
        "nvidia-smi", "--query-compute-apps=gpu_uuid,process_name,used_memory", "--format=csv,noheader"
    ).strip()


@contextmanager
def monitor(folder):
    load = applications()
    (folder / "concurrent.txt").write_text(load + "\n")
    require(not load, "other GPU workloads active")
    with (folder / "telemetry.csv").open("w") as stream:
        p = sub.Popen(["nvidia-smi", "--query-gpu=" + TELEMETRY, "--format=csv", "-l", "30"], stdout=stream)
        try:
            yield
        finally:
            p.terminate()
            p.wait(timeout=10)
            stream.write(exec_text("nvidia-smi", "--query-gpu=" + TELEMETRY, "--format=csv,noheader"))


def snapshot(root, work):
    frozen = root / "freeze"
    frozen.mkdir()
    files = [
        p
        for base in (Path("src/reset"), Path("src/renderer"))
        for p in base.iterdir()
        if p.suffix in (".py", ".cuh", ".cu", ".hpp")
    ]
    files += [
        DOC / "正式验证方案.md",
        DOC / "留出窗口预检.csv",
        DOC / "实验设计/plan_inputs.py",
        Path("data/GeoMol17/sources.csv"),
        Path("data/GeoMol17/geometry.sha256"),
        Path("results/major/m4/models.sha256"),
        Path("scripts/cag_checks.sh"),
        Path("scripts/reset_env.sh"),
        Path("requirements-major.txt"),
    ]
    manifest(Path("."), files, frozen / "sources.sha256")
    tree = work / "tree"
    tree.mkdir()
    with tarfile.open(frozen / "sources.tar.gz", "w:gz") as tar:
        for p in files:
            tar.add(p)
    with tarfile.open(frozen / "sources.tar.gz") as tar:
        tar.extractall(tree, filter="data")
    shutil.copyfile(frozen / "sources.sha256", tree / "sources.sha256")
    verify(tree, "sources.sha256")
    dirs = work / "bin"
    dirs.mkdir()
    with (frozen / "compile.log").open("w") as log:
        procs = [
            sub.Popen(
                ["nvcc", *FLAGS, f"src/reset/{name}.cu", "-o", str(dirs / name)],
                cwd=tree,
                stdout=log,
                stderr=log,
            )
            for name in BINARIES
        ]
        require([p.wait() for p in procs] == [0] * len(procs), "compilation failed")
    manifest(dirs, [dirs / name for name in BINARIES], frozen / "binaries.sha256")
    shutil.copyfile(frozen / "binaries.sha256", dirs / "binaries.sha256")
    # No device binaries are required by the CPU-only archive.
    with tarfile.open(frozen / "binaries.tar.gz", "w:gz") as tar:
        for name in BINARIES:
            tar.add(dirs / name, arcname=name)
    devices(frozen)
    (frozen / "runtime").mkdir()
    sub.run(["bash", "scripts/reset_env.sh", str(frozen / "runtime")], check=True)
    return frozen


def blocks(design):
    cases = pd.read_csv(design / "conditions.csv")
    targets = pd.read_csv(design / "E1_targets.csv")
    require(len(cases) == 121 and len(targets) == 90, "study size")
    require(not cases.duplicated(["experiment", "model", "trace"]).any(), "duplicate case")
    out = []
    for name, rounds in ROUNDS.items():
        items = []
        if name == "E1":
            items = [("REGIS", trace, "") for trace in targets.trace]
        else:
            for c in cases[cases.experiment == name].itertuples():
                if name == "E2" and c.trace.endswith("v250"):
                    continue
                other = c.trace.replace("v213", "v250") if name == "E2" and c.trace.endswith("v213") else ""
                items.append((c.model, c.trace, other))
        random.Random("blocks-CAG-20261227-" + name).shuffle(items)
        for i, (model, a, b) in enumerate(items, 1):
            out.append([name, f"{name}_{i:03}", model, a, b, rounds])
    return pd.DataFrame(out, columns=["source", "block", "model", "first", "second", "rounds"])


def prepare_pilot(root):
    # D02 estimates include warmup, reference generation, extra audits and
    # uninterrupted replays. These are planning numbers, never formal times.
    folder = root / "pilot"
    meta = pd.read_csv(folder / "resources/trial.jobs.csv")
    costs = meta.groupby("kind").seconds.mean()
    t = [
        *pd.read_csv(folder / "timing.log", sep=" ", header=None)[0],
        (folder / "end.utc").read_text().strip(),
    ]
    seconds = pd.to_datetime(t).to_series().diff().dt.total_seconds().to_numpy()[1:]
    rows = []
    for label, s, src, traces in zip(
        ("switch", "stationary", "direction"),
        seconds,
        ("E2", "E2", "E1"),
        (["s4d1v213", "s4d1v250"], ["s4d180v213", "s4d180v250"], ["e1_003"]),
        strict=True,
    ):
        r, _, a = summarize_block(folder / label, root / "design", src, "REGIS", traces, True)
        timed = (r.total.sum() + r.wall.sum()) / 1000
        rows.append([label, len(r), s, timed, s - timed, a.largest_pool.max(), r.peak.max()])
    table = pd.DataFrame(
        rows,
        columns=[
            "profile",
            "configurations",
            "seconds",
            "timed_s",
            "overhead_s",
            "largest_pool",
            "peak_ms",
        ],
    )
    export(table, folder / "budget_inputs.csv")
    t = table.set_index("profile")
    runs = []
    for x in blocks(root / "design").itertuples():
        n = 1 + bool(x.second)
        narm = {"E1": 4, "E2": 24, "E3": 8, "E5": 24}[x.source]
        if x.source == "E1":
            record = t.loc["direction"]
        else:
            record = t.loc["switch" if x.first.split("v")[0].endswith("d1") else "stationary"]
        # Conservative allowance for intermediate dwell, I/O, and synchronization.
        est = 8 + 1.4 * n * narm * (record.overhead_s + record.timed_s * x.rounds) / record.configurations
        runs.append([x.source, x.block, est])
    for k, n in (("isolated", 7176), ("history", 288)):
        runs.append(["E4", k, n * costs[k]])
    export(pd.DataFrame(runs, columns=["source", "block", "estimate_seconds"]), folder / "budget.csv")


def freeze(root, work, models):
    design = root / "design"
    require((root / "checks/end.utc").exists() and (root / "pilot/end.utc").exists(), "C04/D02 incomplete")
    require(
        not any((root / k).exists() for k in [*ROUNDS, "prediction", "E4_E2", "windows"]), "already exposed"
    )
    verify(design, "SHA256SUMS")
    sub.run(["python3", Path(__file__).with_name("cag_policy_test.py")], check=True)
    for h, rel in [x.split("  ", 1) for x in (design / "source_inputs.sha256").read_text().splitlines()]:
        require(digest(Path(rel)) == h, "source traces changed")
    check = pd.read_csv(design / "E1_thresholds.csv")
    require(len(check) == 16200 and not check.duplicated(["trace", "frame"]).any(), "E1 thresholds")
    cases = blocks(design)
    export(cases, design / "blocks.csv")
    for name in ("E2", "E3", "E5"):
        export(pd.DataFrame(generate(design, name)), design / f"E4_order_{name}.csv")
    prepare_pilot(root)
    frozen = snapshot(root, work)
    dutch = Path("results/major/m4/models.sha256")
    expected = dutch.read_text().splitlines()
    for model, record in zip(("REGIS", "DGM"), expected, strict=True):
        require(digest(models[model]) == record.split()[0], "model " + model)
    shutil.copyfile(dutch, frozen / "models.sha256")
    seal(design)
    if not (root / "pilot/checksums.sha256").exists():
        seal(root / "pilot")
    save_json(
        frozen / "design.json",
        {
            "utc": utc(),
            "baseline": "c006be3a5211",
            "slots": SLOTS,
            "host": "node-" + digest(frozen / "devices.csv")[:12],
            "replays": EXPECTED,
            "masks": {"1": "0", "2": "0,1", "4": "0,1,2,3"},
            "device_order": "PCI_BUS_ID",
            "resources": 7464,
            "resource_block": 48,
            "primary": "summed frame times",
            "manifests": {k: digest(root / k / "checksums.sha256") for k in ("design", "pilot", "checks")},
        },
    )
    seal(frozen)
    print("Sealed", frozen, utc(), flush=True)


def fresh(folder):
    if (folder / "checksums.sha256").exists():
        verify(folder)
        return False
    if folder.exists():
        backup = folder.parents[1] / "interruptions"
        backup.mkdir(exist_ok=True)
        folder.rename(backup / (folder.parent.name + "_" + folder.name + "_" + utc().replace(":", "-")))
    folder.mkdir()
    (folder / "start.utc").write_text(utc() + "\n")
    return True


def finish(folder):
    (folder / "end.utc").write_text(utc() + "\n")
    seal(folder)


def check_run(root, work, name):
    frozen = root / "freeze"
    verify(frozen)
    info = json.loads((frozen / "design.json").read_text())
    require(topology() == (frozen / "devices.csv").read_text(), "GPU identity or driver changed")
    require(digest(root / "design/checksums.sha256") == info["manifests"]["design"], "changed design")
    verify(root / "design")
    verify(work / "bin", "binaries.sha256")
    require(digest(work / "bin/binaries.sha256") == digest(frozen / "binaries.sha256"), "wrong executables")
    if name in ("E3", "E5", "E4_E3", "E4_E5", "windows"):
        verify(root / "prediction")
        require((root / "prediction/locked.json").exists(), "prediction must precede holdout")
    if name.endswith("E5"):
        verify(root / "windows")
    return info


def timed_block(root, work, models, item, info, folder):
    source = item.source
    design = root / "design"
    traces = [item.first] + ([item.second] if item.second else [])
    stem = folder / item.block
    prefix = design / (source + "_" + item.model)
    order = ("E2_E5" if source in ("E2", "E5") else source) + "_order.csv"
    cmd = [
        work / "bin/cag_bench",
        models[item.model],
        str(prefix) + ".trace.csv",
        str(prefix) + ".cases.txt",
        design / order,
        stem,
        source,
        info["host"],
        item.model,
        item.block,
        str(info["slots"]),
        str(item.rounds),
        *traces,
    ]
    with monitor(folder), (folder / "run.log").open("x") as log:
        sub.run(
            cmd,
            check=True,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="0,1,2,3",
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                PARALLEL_LISTS="1",
            ),
            stdout=log,
            stderr=log,
        )
    for path in folder.glob("*.csv"):
        if path.name == "telemetry.csv":
            continue
        with (
            path.open("rb") as src,
            gzip.GzipFile(str(path) + ".gz", "wb", compresslevel=4, mtime=0) as dst,
        ):
            shutil.copyfileobj(src, dst)
        path.unlink()
    r, e, a = summarize_block(stem, design, source, item.model, traces)
    for x, n in ((r, "rounds"), (e, "events"), (a, "work")):
        export(x, folder / (n + ".csv.gz"))


def prepare_cache(work, models, model, folder):
    cache = work / "cache"
    cache.mkdir(exist_ok=True)
    start = time.monotonic()
    prefix = cache / model
    if not prefix.with_suffix(".groups").exists():
        sub.run([work / "bin/cag_resource", "prepare", models[model], prefix], check=True)
    hashes = {ext: digest(prefix.with_suffix("." + ext)) for ext in ("groups", "bounds")}
    save_json(folder / (model + ".cache.json"), dict(seconds=time.monotonic() - start, **hashes))
    shutil.copyfile(prefix.with_suffix(".groups"), folder / (model + ".groups"))


def run(root, work, models, name):
    info = check_run(root, work, name)
    dest = root / name
    design = root / "design"
    if (dest / "checksums.sha256").exists():
        print(name, "already complete", flush=True)
        return
    dest.mkdir(exist_ok=True)
    if not (dest / "start.utc").exists():
        (dest / "start.utc").write_text(utc() + "\n")
        save_json(
            dest / "provenance.json",
            {
                "host": info["host"],
                "design": digest(root / "freeze/checksums.sha256"),
                "prediction": digest(root / "prediction/checksums.sha256")
                if name.endswith(("E3", "E5"))
                else None,
            },
        )
    source = name.split("_")[-1]
    used = {"E1": ["REGIS"], "E2": ["REGIS", "DGM"], "E3": ["REGIS"], "E5": ["REGIS", "G1", "G2"]}[source]
    for model in used:
        if model in ("G1", "G2"):
            record = (root / "windows" / model / "geometry.sha256").read_text().splitlines()[0]
        else:
            record = (root / "freeze/models.sha256").read_text().splitlines()[model == "DGM"]
        require(digest(models[model]) == record.split()[0], "wrong geometry " + model)
    if name.startswith("E4"):
        path = design / f"E4_order_{source}.csv"
        with path.open() as h:
            jobs = list(csv.DictReader(h))
        for model in used:
            prepare_cache(work, models, model, dest)
        size = info["resource_block"]
        for j in range(0, len(jobs), size):
            folder = dest / f"part{j // size + 1:03}"
            if not fresh(folder):
                continue
            print(utc(), name, folder.name, f"{j + 1}-{min(len(jobs), j + size)}/{len(jobs)}", flush=True)
            stem = folder / "resources"
            with monitor(folder):
                run_chunk(
                    work / "bin/cag_resource", models, work / "cache", design, jobs[j : j + size], stem
                )
            seq, cards = reduce_chunk(stem)
            export(seq, folder / "sequences.csv.gz")
            export(cards, folder / "cards.csv.gz")
            finish(folder)
    else:
        groups = pd.read_csv(design / "blocks.csv", keep_default_na=False)
        for item in groups[groups.source == name].itertuples():
            folder = dest / item.block
            if not fresh(folder):
                continue
            print(utc(), name, item.block, item.model, item.first, item.second, flush=True)
            timed_block(root, work, models, item, info, folder)
            finish(folder)
    (dest / "end.utc").write_text(utc() + "\n")
    # The batch index commits each sealed block. Its manifest already covers
    # the raw streams, so hashing them again here would be redundant.
    manifest(
        dest,
        [p for p in dest.iterdir() if p.is_file()] + list(dest.glob("*/checksums.sha256")),
        dest / "checksums.sha256",
    )
    print("Completed", name, utc(), flush=True)


def lock(root):
    folder = root / "prediction"
    require(
        not any((root / k).exists() for k in ["E3", "E5", "windows", "E4_E3", "E4_E5"]),
        "holdout already exposed",
    )
    verify(root / "freeze")
    expected = {
        s.split("  ", 1)[1]: s.split("  ", 1)[0]
        for s in (root / "freeze/sources.sha256").read_text().splitlines()
    }
    require(
        digest(Path(__file__).with_name("cag_policy.py")) == expected["src/reset/cag_policy.py"],
        "changed policy",
    )
    for name in ("E2", "E4_E2"):
        verify(root / name)
    x = pd.concat([pd.read_csv(p) for p in sorted((root / "E2").glob("*/rounds.csv.gz"))])
    m = pd.concat([pd.read_csv(p) for p in sorted((root / "E4_E2").glob("*/sequences.csv.gz"))])
    require(len(x) == EXPECTED["E2"] and m.job.nunique() == 1512, "training missing")
    folder.mkdir()
    t = utc()
    fit(x, m, folder)
    save_json(
        folder / "locked.json",
        {
            "start": t,
            "utc": utc(),
            "algorithm": digest(Path(__file__).with_name("cag_policy.py")),
            "inputs": {
                k: digest(root / k / "checksums.sha256") for k in ("E2", "E4_E2", "freeze", "design")
            },
            "predictions": digest(folder / "predictions.csv"),
            "choices": digest(folder / "forecast.csv"),
        },
    )
    seal(folder)
    print("Predictions locked", utc(), flush=True)


def windows(root, work, source):
    check_run(root, work, "windows")
    dest = root / "windows"
    if (dest / "checksums.sha256").exists():
        return
    dest.mkdir(exist_ok=True)
    if not (dest / "start.utc").exists():
        (dest / "start.utc").write_text(utc() + "\n")
    for name in ("G1", "G2"):
        target = work / name
        folder = dest / name
        if not fresh(folder):
            continue
        require(not target.exists(), "window export path already exists")
        with (folder / "export.log").open("x") as log:
            sub.run(
                ["python3", work / "tree/src/reset/major_geomol.py", source, target, "--window", name],
                cwd=work / "tree",
                stdout=log,
                stderr=log,
                check=True,
            )
        for file in ("sources.csv", "geometry.sha256", "layers.csv", "window.txt"):
            shutil.copyfile(target / file, folder / file)
        finish(folder)
    finish(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("geomol", type=Path)
    parser.add_argument(
        "operations", nargs="+", choices=["freeze", "lock", "windows", *ROUNDS, "E4_E2", "E4_E3", "E4_E5"]
    )
    args = parser.parse_args()
    work = args.work.absolute()
    work.mkdir(exist_ok=True, parents=True)
    models = {
        "REGIS": args.models.absolute() / "cells.bin",
        "DGM": args.models.absolute() / "dgm/cells.bin",
        "G1": work / "G1/cells.bin",
        "G2": work / "G2/cells.bin",
    }
    for key in ("DETAILS", "LIST_DIAG", "PREFIX_DIAG", "DUMP", "MAPS", "SNAPSHOT", "LAYERS", "CONTINUOUS"):
        os.environ.pop(key, None)
    for task in args.operations:
        if task == "freeze":
            freeze(args.root, work, models)
        elif task == "lock":
            lock(args.root)
        elif task == "windows":
            windows(args.root, work, args.geomol.absolute())
        else:
            run(args.root, work, models, task)


if __name__ == "__main__":
    main()
