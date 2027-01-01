"""Replay a paired 31-model workload with one independent CUDA process per GPU."""

import argparse
import csv
import gzip
import json
import os
import random
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import experiment_sessions as baseline
from experiment import (
    GPUS,
    HERE,
    LENGTH,
    ROOT,
    TRACE,
    check,
    coefficients,
    digest,
    placement,
    read,
)
from experiment_sessions import make_sessions

MODES = {"mixed": 0, "sync25": 25, "sync50": 50, "sync75": 75, "together": 100}
POLICIES = ("key", "table", "online", "feasible", "immediate", "rolling")
ABLATIONS = ("no_feedback", "no_margin", "no_feedback_no_margin", "mean", "count")
MARGIN = 6.0
CALIBRATION = HERE / "实测" / "calibration"


def costs(items):
    # Freeze the same development trace for every placement and replicate.
    with TemporaryDirectory() as tmp:
        for g in GPUS:
            path = Path(tmp) / f"{g}.calibration.csv"
            source = CALIBRATION / (path.name + ".gz")
            path.write_bytes(gzip.decompress(source.read_bytes()))
        return coefficients(Path(tmp), items, placement(items))


def layout(items, coeff, name):
    baseline = placement(items)
    if name == "fixed":
        return baseline
    # Preserve both physical copies and logical session IDs. Minimize the
    # worst normalized GPU load over start/update and both rendering methods.
    models = list(range(len(items)))
    sizes = [int(item["static_bytes"]) for item in items]
    weights = [coeff[i, 0] + coeff[i, 1] for i in models]
    means = [sum(col) / 2 for col in zip(*weights)]
    current = [g for i in models for g in baseline[i]]
    limit = max(
        sum(sizes[j // 2] for j, gpu in enumerate(current) if gpu == g) for g in GPUS
    )

    def score(candidate):
        memory = [0] * 4
        work = [[0.0] * 4 for _ in GPUS]
        for j, g in enumerate(candidate):
            memory[g] += sizes[j // 2]
            if memory[g] > limit:
                return (float("inf"),)
            for k, v in enumerate(weights[j // 2]):
                work[g][k] += v
        ratios = [v / means[k] for row in work for k, v in enumerate(row)]
        return max(ratios), sum((r - 1) ** 2 for r in ratios)

    best = score(current)
    while True:
        winner = current
        for a, b in combinations(range(len(current)), 2):
            g, h = current[a], current[b]
            if g == h or current[a ^ 1] == h or current[b ^ 1] == g:
                continue
            trial = current.copy()
            trial[a], trial[b] = h, g
            value = score(trial)
            if value < best:
                winner, best = trial, value
        if winner is current:
            break
        current = winner
    return {i: (current[2 * i], current[2 * i + 1]) for i in models}


def phases(seed, mode, count):
    rng = random.Random(seed)
    shifts = [rng.randrange(LENGTH) for _ in range(count)]
    for sid in rng.sample(range(count), count * MODES[mode] // 100):
        shifts[sid] = 0
    return shifts


def plans(config):
    for seed in range(config["first_seed"], config["first_seed"] + config["seeds"]):
        rng = random.Random(seed ^ 0x62A1)
        modes = config["modes"].copy()
        rng.shuffle(modes)
        for mode in modes:
            policies = config["policies"].copy()
            rng.shuffle(policies)
            for policy in policies:
                yield seed, mode, policy


def methods(policy, sessions, coeff, shifts):
    if policy in ("online", "feasible"):
        baseline.ONLINE_MARGIN = baseline.FEASIBLE_MARGIN = MARGIN
        scheduler = (
            baseline.schedule_online
            if policy == "online"
            else baseline.schedule_feasible
        )
        result = scheduler(sessions, coeff, shifts)
        return {sid: method for jobs in result for sid, _, method, _ in jobs}
    return {s["session"]: int(policy == "table") for s in sessions}


def sources():
    files = [
        HERE / name
        for name in (
            "rolling.cu",
            "rolling.py",
            "experiment.py",
            "experiment_sessions.py",
            "models.csv",
        )
    ]
    files.extend([TRACE, *CALIBRATION.glob("*.csv.gz")])
    for folder in ("clipping", "renderer"):
        files.extend((ROOT / "ch3" / "src" / folder).glob("*"))
    return {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted(files)
        if p.suffix in (".cu", ".cuh", ".hpp", ".py", ".csv", ".gz")
    }


def setup(args, items, sessions, coeff):
    paths = [args.dutch / "cells.bin", args.dutch / "dgm/cells.bin"]
    paths.extend(args.library / (x["model"] + ".bin") for x in items[2:])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item, sha in zip(items, pool.map(digest, paths), strict=True):
            check(sha == item["sha256"], item["model"])
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    cards = list(csv.reader(info.splitlines()))
    check(
        len(cards) == 4 and all(int(row[2]) < 100 for row in cards),
        "expected four idle GPUs",
    )
    config = {
        "layout": args.layout,
        "steps": args.steps,
        "seeds": args.seeds,
        "first_seed": args.first_seed,
        "policies": args.policies,
        "modes": args.modes,
        "margin": MARGIN,
        "binary": digest(args.worker),
        "sources": sources(),
        "cards": cards,
        "compiler": subprocess.check_output(["nvcc", "--version"], text=True),
    }
    if any(p in ABLATIONS for p in args.policies):
        config["margins_ms"] = {
            p: 0.0 if p in ("no_margin", "no_feedback_no_margin") else MARGIN
            for p in args.policies
        }
    if "count" in args.policies:
        # Two copies per model. The same P1 all-key price applies on every GPU.
        config["request_ms"] = statistics.mean(
            (b + (LENGTH - 1) * u) / LENGTH
            for (_, method), (b, u) in coeff.items()
            if method == 0
        )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    with (args.out / "sessions.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=["session", "model", "gpu"])
        writer.writeheader()
        writer.writerows(sessions)
    return paths, config


def execute(args):
    items = read(HERE / "models.csv")
    coeff = costs(items)
    sessions = make_sessions(items, layout(items, coeff, args.layout))
    paths, config = setup(args, items, sessions, coeff)
    jobs = [[s for s in sessions if s["gpu"] == g] for g in GPUS]
    workers = []

    def expect(worker, message):
        actual = worker.stdout.readline().strip()
        check(actual == message, (message, actual, worker.poll()))

    try:
        for g in GPUS:
            worker = subprocess.Popen(
                [args.worker.resolve(), args.out / str(g), TRACE],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PARALLEL_LISTS="1"),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            workers.append(worker)
            print(len(jobs[g]), file=worker.stdin)
            for s in jobs[g]:
                m = s["model"]
                print(
                    s["session"],
                    items[m]["model"],
                    items[m]["quads"],
                    json.dumps(str(paths[m].resolve()), ensure_ascii=False),
                    *coeff[m, 0],
                    *coeff[m, 1],
                    file=worker.stdin,
                )
            worker.stdin.flush()
        for w in workers:
            ready = w.stdout.readline().strip()
            check(
                ready == "loaded v2"
                or (ready == "loaded" and "margins_ms" not in config),
                ("worker failed to load or needs recompilation", ready, w.poll()),
            )
        print("All 62 copies audited", flush=True)
        with (args.out / "blocks.csv").open("x") as index:
            log = csv.writer(index, lineterminator="\n")
            log.writerow(
                [
                    "block",
                    "seed",
                    "mode",
                    "policy",
                    "t0_ns",
                    "gpu0",
                    "gpu1",
                    "gpu2",
                    "gpu3",
                    "sha256",
                ]
            )
            for block, (seed, mode, policy) in enumerate(plans(config)):
                shifts = phases(seed, mode, len(sessions))
                selected = methods(policy, sessions, coeff, shifts)
                margin = config.get("margins_ms", {}).get(policy, MARGIN)
                for g, w in enumerate(workers):
                    print(block, args.steps, seed % 62, policy, margin, file=w.stdin)
                    if policy == "count":
                        print(config["request_ms"], file=w.stdin)
                    for s in jobs[g]:
                        sid = s["session"]
                        print(sid, shifts[sid], selected[sid], file=w.stdin)
                    w.stdin.flush()
                for w in workers:
                    expect(w, f"ready {block}")
                t0 = time.monotonic_ns() + 100_000_000
                for w in workers:
                    print(t0, file=w.stdin, flush=True)
                memory = []
                for w in workers:
                    result = w.stdout.readline().split()
                    check(result[:2] == ["done", str(block)], (block, result))
                    memory.append(int(result[2]))
                # Persist the completed block before the workers may reuse their buffers.
                archive = args.out / f"{block:04d}.zip"
                with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=1) as file:
                    for g in GPUS:
                        for label in ("frames", "ticks"):
                            raw = args.out / f"{g}.{label}.csv"
                            file.write(raw, raw.name)
                log.writerow([block, seed, mode, policy, t0, *memory, digest(archive)])
                index.flush()
                print(block, seed, mode, policy, "done", flush=True)
        for w in workers:
            print(-1, file=w.stdin, flush=True)
        for w in workers:
            check(w.wait() == 0, "worker error")
    finally:
        for w in workers:
            if w.poll() is None:
                w.terminate()
            w.wait()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--worker", type=Path, default=ROOT / "runs/ch4-rolling")
    cli.add_argument("--dutch", type=Path, default=Path("/tmp/ch3"))
    cli.add_argument("--library", type=Path, default=ROOT / "runs/region-library-31")
    cli.add_argument("--layout", choices=["fixed", "balanced"], required=True)
    cli.add_argument("--first-seed", type=int, required=True)
    cli.add_argument("--seeds", type=int, default=3)
    cli.add_argument("--steps", type=int, choices=[180, 3600], default=180)
    cli.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    cli.add_argument(
        "--policies", nargs="+", choices=POLICIES + ABLATIONS, default=list(POLICIES)
    )
    args = cli.parse_args()
    check(args.seeds > 0 and args.first_seed >= 0, "invalid seed range")
    for options in (args.modes, args.policies):
        check(len(options) == len(set(options)), "duplicate condition")
    for key in ("FEASIBLE_MARGIN", "ONLINE_MARGIN"):
        check(
            float(os.environ.get(key, MARGIN)) == MARGIN, "use the frozen 6 ms margin"
        )
    execute(args)
