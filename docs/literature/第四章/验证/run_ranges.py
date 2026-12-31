"""Reproduce the two-model, four-GPU checks in 实验设计.md (Python 3.11+)."""
import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
VIEWS = ("P1", "P4", "Q1", "Q4")
MODELS = ("REGIS", "G_08_01")
FLAGS = ["-O3", "-std=c++17", "-arch=sm_89", "--fmad=false", "-Xcompiler=-ffp-contract=off",
         "-Isrc/renderer", "-Isrc/clipping", "-Isrc/reset"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def group(commands, report):
    workers = []
    try:
        for i, cmd in enumerate(commands):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PARALLEL_LISTS="1")
            workers.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True))
        for i, worker in enumerate(workers):
            msg, _ = worker.communicate()
            print(i, msg.strip() or f"exit {worker.returncode}", file=report, flush=True)
            if worker.returncode:
                raise RuntimeError(f"GPU {i} exited with code {worker.returncode}")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
            worker.wait()


def merge(pattern, wd, output):
    header = None
    resident = pattern.startswith("resident_")
    prefix = "model,view," if resident else "model,"
    data = io.StringIO()
    for model in MODELS:
        files = sorted((wd / model).glob(pattern))
        if not files:
            raise ValueError(f"No records for {model}/{pattern}")
        for path in files:
            with path.open() as f:
                title = next(f)
                if header is None:
                    header = title
                    data.write(prefix + header)
                if title != header:
                    raise ValueError(f"Unexpected columns in {path}")
                view = path.name.split("_")[1].split(".")[0] + "," if resident else ""
                for line in f:
                    data.write(model + "," + view + line)
    if output.suffix == ".gz":
        output.write_bytes(gzip.compress(data.getvalue().encode(), mtime=0))
    else:
        output.write_text(data.getvalue(), encoding="utf-8")


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("inputs", nargs=2, type=Path, help="REGIS cells.bin and GeoMol17 G_08_01.bin")
    cli.add_argument("--root", type=Path, help="repository root when executing a separate source copy")
    cli.add_argument("--nvcc", default="nvcc")
    args = cli.parse_args()
    root = args.root.resolve() if args.root else HERE.parents[3]
    table = root / "docs/literature/第四章/模型库/models.csv"
    trace = root / "results/validation/design/E5_REGIS.trace.csv"
    with table.open() as f:
        hashes = {r["model"]: r["sha256"] for r in csv.DictReader(f)}
    sources = [HERE / "history_trace.cu", HERE / "range_cache.cu", HERE / "resident.cu"]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with (out / "run.txt").open("w") as report, tempfile.TemporaryDirectory() as temporary:
        wd = Path(temporary)
        for model, path in zip(MODELS, args.inputs, strict=True):
            if sha(path) != hashes[model]:
                raise ValueError(f"Geometry mismatch for {model}")
            print(hashes[model], model, file=report)
        for f in [Path(__file__), *sources, HERE / "range_core.cuh", trace]:
            print(sha(f), f.name, file=report)
        print(" ".join(FLAGS), file=report)
        for cmd in ([args.nvcc, "--version"], ["nvidia-smi", "--query-gpu=index,name,memory.total,"
                    "memory.used,utilization.gpu,driver_version", "--format=csv"]):
            print(subprocess.check_output(cmd, text=True), file=report)
        for f in sources:
            subprocess.run([args.nvcc, *FLAGS, f, "-o", wd / f.stem], cwd=root, check=True)
        for model, cells in zip(MODELS, args.inputs, strict=True):
            d = wd / model
            d.mkdir()
            for exe, tag in (("history_trace", "trace"), ("range_cache", "audit")):
                print(model, exe, flush=True)
                print(model, exe, file=report)
                group([[wd/exe, cells, trace, view, d/f"{tag}_{view}.csv"] for view in VIEWS], report)
            for view in VIEWS:
                print(model, "replica", view, flush=True)
                print(model, "replica", view, file=report)
                group([[wd/"range_cache", cells, trace, view, d/f"cards_{view}_{i}.csv", str(i)]
                       for i in range(4)], report)
            for view in ("P4", "Q4"):
                print(model, "resident", view, flush=True)
                print(model, "resident", view, file=report, flush=True)
                env = dict(os.environ, PARALLEL_LISTS="1", CUDA_VISIBLE_DEVICES="0,1,2,3")
                subprocess.run([wd/"resident", cells, trace, view, d/f"resident_{view}.csv"],
                               check=True, stdout=report, env=env)
        merge("resident_*.csv", wd, out/"resident.csv.gz")
        merge("resident_*.csv.memory", wd, out/"memory.csv")
        merge("trace_*.csv", wd, out/"history.csv.gz")
        merge("audit_*.csv", wd, out/"audit.csv")
        merge("audit_*.csv.events", wd, out/"events.csv")
        merge("cards_*.csv", wd, out/"cards.csv")


if __name__ == "__main__":
    run()
