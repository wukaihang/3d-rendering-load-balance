"""Reproduce the frozen inputs on CPU or launch a new, isolated GPU campaign."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R


import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile

from snapshot import ROOT, CAMPAIGN, baseline, entries, require, sha, verify_campaign
from sources import ORIGINAL, read_sources

TRIALS = ("E2", "E4_E2", "lock", "windows", "E3", "E4_E3", "E5", "E4_E5", "E1")
PLANNER = "docs/第三章小论文/预审/实验设计/plan_inputs.py"
TARGET_FILES = (
    "E1_REGIS.trace.csv",
    "E1_REGIS.cases.txt",
    "E1_thresholds.csv",
    "E1_coverage.csv",
)


def restore(name, destination):
    """Use the original directory layout only inside the private build tree."""
    folder = CAMPAIGN / name
    checksum = entries(folder / "checksums.sha256")[Path(ORIGINAL)]
    for key, data in read_sources(folder, checksum).items():
        target = destination / key
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)


def generate(tree, design):
    # The historical view-exclusion scan must see only pre-campaign cameras.
    prior = R("results/baselines")
    needed = {baseline(p) for p in entries(CAMPAIGN / "design/source_inputs.sha256")}
    needed.update(prior.rglob("*trace*.csv"))
    needed.add(prior / "revision/tiles/cold.csv")
    for path in sorted(needed):
        item = tree / "results" / path.relative_to(prior)
        item.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, item)
    subprocess.run(
        [sys.executable, "-B", R("experiments/plan_inputs.py"), design],
        cwd=tree,
        check=True,
    )
    reference = CAMPAIGN / "design"
    require(
        (design / "SHA256SUMS").read_bytes() == (reference / "SHA256SUMS").read_bytes(),
        "input manifest",
    )
    for item in entries(reference / "SHA256SUMS"):
        require((design / item).read_bytes() == (reference / item).read_bytes(), item)
    # E1 uses the measured FP32 thresholds. Reusing these files preserves the exact trajectory.
    for name in TARGET_FILES:
        shutil.copyfile(reference / name, design / name)


def prepare(destination):
    verify_campaign()
    require(
        not destination.is_relative_to(R("results")),
        "reserve results/ for the paper",
    )
    destination.mkdir(parents=True, exist_ok=False)
    source = destination / "source"
    restore("freeze", source)
    restore("checks", destination / "diagnostics")
    generate(source, destination / "run/design")
    # Only the sealed planning data are carried over, never a measured block or prediction.
    shutil.copytree(CAMPAIGN / "pilot", destination / "run/pilot")
    print(f"Inputs and source packages reproduced in {destination}", flush=True)


def check_inputs():
    with tempfile.TemporaryDirectory() as temp:
        job = Path(temp) / "check"
        prepare(job)
        exe = job / "traces"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Isrc/renderer",
                "experiments/check_traces.cpp",
                "-o",
                exe,
            ],
            cwd=ROOT,
            check=True,
        )
        design = job / "run/design"
        subprocess.run([exe, *sorted(design.glob("E[235]_*.cases.txt"))], check=True)
        subprocess.run(
            [sys.executable, "-B", "src/reset/cag_policy_test.py"],
            cwd=job / "source",
            check=True,
        )


def check_models(models, rasters):
    """Reject mismatched external inputs before occupying any of the GPUs."""
    for path, expected in entries(CAMPAIGN / "freeze/models.sha256").items():
        file = models / path
        require(file.is_file() and sha(file) == expected, file)
    with (R("data/GeoMol17/sources.csv")).open(newline="") as stream:
        for row in csv.DictReader(stream):
            file = rasters / Path(row["url"]).name
            require(file.is_file() and sha(file) == row["sha256"], file)
    print("Dutch geometry and seven GeoMol17 rasters verified.", flush=True)


def measure(job, models, rasters):
    require(not job.exists(), f"output already exists: {job}")
    check_models(models, rasters)
    for program in ("nvcc", "nvidia-smi", "g++"):
        require(shutil.which(program), program)
    prepare(job)
    target = job / "run"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("PYTHONPATH", None)
    subprocess.run(
        ["bash", "scripts/cag_checks.sh", models, target / "checks"],
        cwd=job / "diagnostics",
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "src/reset/cag_checks.py",
            target / "checks",
            job / "coverage",
        ],
        cwd=job / "source",
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-u",
            "src/reset/cag_run.py",
            target,
            job / "build",
            models,
            rasters,
            "freeze",
            *TRIALS,
        ],
        cwd=job / "source",
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_subparsers(dest="action", required=True)
    task.add_parser(
        "check",
        help="rebuild inputs on CPU, compile the trace reader and check policies",
    )
    task.add_parser(
        "prepare", help="restore source and inputs without running CUDA"
    ).add_argument("out", type=Path)
    gpu = task.add_parser(
        "measure", help="run C01–C05 and all formal stages on four GPUs"
    )
    for flag in ("models", "rasters", "out"):
        gpu.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "check":
        check_inputs()
    elif args.action == "prepare":
        prepare(args.out.resolve())
    else:
        measure(args.out.resolve(), args.models.resolve(), args.rasters.resolve())


if __name__ == "__main__":
    main()
