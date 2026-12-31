"""Freeze a two-copy map, measure P, and compare fixed bindings on Q."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE = ROOT / "ch3/results/validation/design/E5_REGIS.trace.csv"
METHODS = ("final", "sortedH")
POLICIES = ("count_key", "count_table", "count_mean", "work", "phase", "joint")
GPUS = range(4)
LENGTH = 15
BUDGET = 1000 / 60


def check(ok, err):
    if not ok:
        raise ValueError(err)


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def placement(items):
    # Balance geometry plus the fixed sparse-frame workspace on two distinct devices.
    memory = [0] * 4
    mapped = {}
    for i in sorted(
        range(len(items)), key=lambda k: (-int(items[k]["static_bytes"]), k)
    ):
        options = sorted(GPUS, key=lambda g: (memory[g], g))
        # Prefer diversity among the least-loaded pairs that fit a 5% size window.
        margin = 0.05 * (memory[options[1]] or 1)
        eligible = [g for g in options[1:] if memory[g] <= memory[options[1]] + margin]
        second = eligible[i % len(eligible)]
        mapped[i] = (options[0], second)
        for g in mapped[i]:
            memory[g] += (
                int(items[i]["static_bytes"]) + 24 * 1920 * 1080 + 259200 + 2040
            )
    return mapped


def coefficients(folder, items, mapping):
    costs = defaultdict(list)
    for gpu in GPUS:
        rows = read(folder / f"{gpu}.calibration.csv")
        found = set()
        for row in rows:
            frame = int(row["frame"])
            name, method = row["model"], row["method"]
            idx = (name, method, frame)
            check(idx not in found and float(row["ms"]) > 0, "calibration record")
            found.add(idx)
            costs[name, method, frame % LENGTH == 0].append(float(row["ms"]))
        wanted = {
            (items[i]["model"], m, t)
            for i in mapping
            if gpu in mapping[i]
            for m in METHODS
            for t in range(180)
        }
        check(found == wanted, "incomplete calibration")
    return {
        (i, j): tuple(
            statistics.mean(costs[r["model"], m, start]) for start in (True, False)
        )
        for i, r in enumerate(items)
        for j, m in enumerate(METHODS)
    }


def schedule(kind, mapping, coeff, shifts, order):
    # Known periodic offsets in this mechanism test. No Q timings enter the solver.
    load = [[0.0] * LENGTH for _ in GPUS]
    assignments = [[] for _ in GPUS]
    for i in order:

        def mean_cost(j, user=i):
            b, u = coeff[user, j]
            return (b + (LENGTH - 1) * u) / LENGTH

        if kind == "count_key":
            candidates = [0]
        elif kind == "count_table":
            candidates = [1]
        elif kind == "joint":
            candidates = [0, 1]
        else:
            candidates = [min((0, 1), key=mean_cost)]
        choices = []
        for g in mapping[i]:
            for j in candidates:
                b, u = coeff[i, j]
                updated = [
                    v + (b if (t + shifts[i]) % LENGTH == 0 else u)
                    for t, v in enumerate(load[g])
                ]
                if kind.startswith("count_"):
                    cost = (len(assignments[g]),)
                elif kind == "work":
                    cost = (sum(updated),)
                else:
                    over = sum(
                        max(0.0, x - BUDGET) - max(0.0, y - BUDGET)
                        for x, y in zip(updated, load[g], strict=True)
                    )
                    concentration = sum(
                        x * x - y * y for x, y in zip(updated, load[g], strict=True)
                    )
                    cost = (over, mean_cost(j), concentration)
                choices.append((cost, g, j, updated))
        _, g, j, load[g] = min(choices)
        assignments[g].append((i, j, shifts[i]))
    for assigned in assignments:
        assigned.sort()
    return assignments


def plans(items, mapping, coeff):
    index = 0
    for rep in range(3):
        rng = random.Random(12031 + rep)
        order = list(range(len(items)))
        rng.shuffle(order)
        shifts = [rng.randrange(LENGTH) for _ in items]
        for mode in ("together", "mixed") if rep % 2 == 0 else ("mixed", "together"):
            offsets = [0] * len(items) if mode == "together" else shifts
            policies = list(POLICIES)
            rng.shuffle(policies)
            for policy in policies:
                yield (
                    index,
                    rep,
                    mode,
                    policy,
                    schedule(policy, mapping, coeff, offsets, order),
                )
                index += 1


def execute(args):
    out = args.out.resolve()
    items = read(args.library / "models.csv")
    mapping = placement(items)
    paths = [args.dutch / "cells.bin", args.dutch / "dgm/cells.bin"]
    paths.extend(args.library / (x["model"] + ".bin") for x in items[2:])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, sha in enumerate(pool.map(digest, paths)):
            check(sha == items[i]["sha256"], paths[i])
    check(
        digest(args.library / "models.csv") == digest(HERE / "models.csv"),
        "catalogue mismatch",
    )
    out.mkdir(parents=True, exist_ok=False)
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,driver_version",
            "--format=csv",
        ],
        text=True,
    )
    (out / "environment.txt").write_text(
        info
        + subprocess.check_output(["nvcc", "--version"], text=True)
        + "\n".join(
            f"{digest(p)}  {p.name}"
            for p in (
                TRACE,
                HERE / "models.csv",
                HERE / "library.cu",
                Path(__file__),
                args.worker,
            )
        )
        + "\n"
    )
    with (out / "placement.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["user", "model", "first", "second"])
        for i, r in enumerate(items):
            writer.writerow([i, r["model"], *mapping[i]])

    def wait_for(message):
        for gpu, worker in enumerate(workers):
            response = worker.stdout.readline().strip()
            check(response == message, (gpu, response, message))

    workers = []
    try:
        for gpu in GPUS:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PARALLEL_LISTS="1")
            w = subprocess.Popen(
                [args.worker.resolve(), out / str(gpu), TRACE],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            workers.append(w)
            local = [i for i in mapping if gpu in mapping[i]]
            print(len(items), len(local), file=w.stdin)
            for i in local:
                r = items[i]
                single = int(r["source"] in ("BEM", "OMM", "USM"))
                print(
                    i,
                    r["model"],
                    r["quads"],
                    single,
                    json.dumps(str(paths[i].resolve()), ensure_ascii=False),
                    file=w.stdin,
                )
            w.stdin.flush()
        wait_for("loaded")
        print("All replicas loaded and checked.", flush=True)
        for w in workers:
            print("calibrate", file=w.stdin, flush=True)
        wait_for("calibrated")
        coeff = coefficients(out, items, mapping)
        with (out / "bindings.csv").open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                ["block", "round", "mode", "policy", "gpu", "user", "method", "shift"]
            )
            for index, rep, mode, policy, assignments in plans(items, mapping, coeff):
                for g, w in enumerate(workers):
                    print(index, len(assignments[g]), rep, file=w.stdin)
                    for i, j, phase in assignments[g]:
                        writer.writerow(
                            [index, rep, mode, policy, g, i, METHODS[j], phase]
                        )
                        print(i, j, phase, file=w.stdin)
                    w.stdin.flush()
                f.flush()
                wait_for(f"ready {index}")
                t0 = time.monotonic_ns() + 200_000_000
                for w in workers:
                    print(t0, file=w.stdin, flush=True)
                wait_for(f"done {index}")
                print(index, rep, mode, policy, "done", flush=True)
        for w in workers:
            print(-1, file=w.stdin, flush=True)
        for w in workers:
            check(w.wait() == 0, "worker error")
    finally:
        for w in workers:
            if w.poll() is None:
                w.terminate()
            w.wait()
    for path in sorted(out.glob("*.csv")):
        if (
            path.name == "placement.csv"
            or "inventory" in path.name
            or "memory" in path.name
        ):
            continue
        path.with_suffix(".csv.gz").write_bytes(
            gzip.compress(path.read_bytes(), compresslevel=6, mtime=0)
        )
        path.unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", type=Path)
    cli.add_argument(
        "dutch", type=Path, help="directory with cells.bin and dgm/cells.bin"
    )
    cli.add_argument("library", type=Path, help="output of build.py")
    cli.add_argument("out", type=Path)
    execute(cli.parse_args())
