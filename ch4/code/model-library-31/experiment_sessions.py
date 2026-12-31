"""Run two user sessions per model on its two replicas.

The model geometry and tables are loaded by the unchanged model-library worker.
Each model contributes two sessions, one fixed to each of its two replica GPUs;
both sessions use the same view segment but can have independent phases.  This
is a multi-user, multi-model baseline between the one-session baseline and a
per-user private-table experiment.
"""

import argparse
import csv
import gzip
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiment import (
    BUDGET,
    GPUS,
    HERE,
    LENGTH,
    METHODS,
    POLICIES,
    TRACE,
    check,
    coefficients,
    digest,
    placement,
    read,
)

FEASIBLE_MARGIN = float(os.environ.get("FEASIBLE_MARGIN", "6"))
ONLINE_MARGIN = float(os.environ.get("ONLINE_MARGIN", "2"))


def make_sessions(items, mapping):
    sessions = []
    for model in range(len(items)):
        for gpu in mapping[model]:
            sessions.append({"session": len(sessions), "model": model, "gpu": gpu})
    return sessions


def schedule(kind, sessions, coeff, shifts, order):
    if kind == "feasible":
        return schedule_feasible(sessions, coeff, shifts)
    if kind == "online":
        return schedule_online(sessions, coeff, shifts)
    load = [[0.0] * LENGTH for _ in GPUS]
    assignments = [[] for _ in GPUS]
    for slot in order:
        session = sessions[slot]
        model, gpu = session["model"], session["gpu"]

        def mean_cost(j, user=model):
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
        for j in candidates:
            b, u = coeff[model, j]
            updated = [
                v
                + (b if (t + shifts[session["session"]]) % LENGTH == 0 else u)
                for t, v in enumerate(load[gpu])
            ]
            if kind.startswith("count_"):
                cost = (len(assignments[gpu]),)
            elif kind == "work":
                cost = (sum(updated),)
            else:
                over = sum(
                    max(0.0, x - BUDGET) - max(0.0, y - BUDGET)
                    for x, y in zip(updated, load[gpu], strict=True)
                )
                concentration = sum(
                    x * x - y * y for x, y in zip(updated, load[gpu], strict=True)
                )
                cost = (over, mean_cost(j), concentration)
            choices.append((cost, j, updated))
        _, method, load[gpu] = min(choices)
        assignments[gpu].append(
            (session["session"], model, method, shifts[session["session"]])
        )
    for assigned in assignments:
        assigned.sort()
    return assignments


def schedule_online(sessions, coeff, shifts):
    """Phase-oblivious online-safe assignment for the current active set.

    The worker is not allowed to know future view-switch phases.  Therefore
    every session's worst-case starting frame is reserved on its fixed GPU.
    Candidate methods are admitted only while the sum of these maxima stays
    under the 60 Hz budget minus a safety margin.
    """
    bound = [0.0] * len(GPUS)
    for session in sessions:
        model, gpu = session["model"], session["gpu"]
        b, u = coeff[model, 0]
        bound[gpu] += max(b, u)

    candidates = []
    for session in sessions:
        model, gpu = session["model"], session["gpu"]
        b0, u0 = coeff[model, 0]
        b1, u1 = coeff[model, 1]
        saving = (b0 + (LENGTH - 1) * u0 - b1 - (LENGTH - 1) * u1) / LENGTH
        delta = max(b1, u1) - max(b0, u0)
        if saving > 0:
            candidates.append((saving, delta, session))
    candidates.sort(key=lambda item: item[0], reverse=True)

    selected = set()
    limit = BUDGET - ONLINE_MARGIN
    for saving, delta, session in candidates:
        gpu = session["gpu"]
        if bound[gpu] + delta <= limit:
            bound[gpu] += delta
            selected.add(session["session"])

    assignments = [[] for _ in GPUS]
    for session in sessions:
        model = session["model"]
        method = 1 if session["session"] in selected else 0
        assignments[session["gpu"]].append(
            (session["session"], model, method, shifts[session["session"]])
        )
    for assigned in assignments:
        assigned.sort()
    return assignments


def schedule_feasible(sessions, coeff, shifts):
    """Keep all sessions on their fixed GPUs; use a candidate table only when
    the 15-frame steady profile remains below the 60 Hz budget with a margin.
    """
    load = [[0.0] * LENGTH for _ in GPUS]
    for session in sessions:
        gpu, model = session["gpu"], session["model"]
        b, u = coeff[model, 0]
        for t in range(LENGTH):
            load[gpu][t] += b if (t + shifts[session["session"]]) % LENGTH == 0 else u

    candidates = []
    for session in sessions:
        model = session["model"]
        b0, u0 = coeff[model, 0]
        b1, u1 = coeff[model, 1]
        saving = (b0 + (LENGTH - 1) * u0 - b1 - (LENGTH - 1) * u1) / LENGTH
        if saving > 0:
            candidates.append((saving, session, b0, u0, b1, u1))
    candidates.sort(key=lambda item: item[0], reverse=True)

    selected = set()
    limit = BUDGET - FEASIBLE_MARGIN
    for saving, session, b0, u0, b1, u1 in candidates:
        gpu, shift = session["gpu"], shifts[session["session"]]
        trial = load[gpu][:]
        for t in range(LENGTH):
            trial[t] += b1 - b0 if (t + shift) % LENGTH == 0 else u1 - u0
        if max(trial) <= limit:
            load[gpu] = trial
            selected.add(session["session"])

    assignments = [[] for _ in GPUS]
    for session in sessions:
        model = session["model"]
        method = 1 if session["session"] in selected else 0
        assignments[session["gpu"]].append(
            (session["session"], model, method, shifts[session["session"]])
        )
    for assigned in assignments:
        assigned.sort()
    return assignments


def plans(sessions, coeff, reps=3, modes=None, policies=None):
    index = 0
    for rep in range(reps):
        rng = random.Random(12031 + rep)
        order = list(range(len(sessions)))
        rng.shuffle(order)
        shifts = [rng.randrange(LENGTH) for _ in sessions]
        order_modes = tuple(modes) if modes is not None else (
            ("together", "mixed") if rep % 2 == 0 else ("mixed", "together")
        )
        for mode in order_modes:
            if mode == "together":
                offsets = [0] * len(sessions)
            elif mode == "mixed":
                offsets = shifts
            elif mode.startswith("sync"):
                percent = int(mode[4:])
                check(0 < percent < 100, "sync percentage")
                select = random.Random(12031 + rep * 1000 + percent)
                chosen = set(
                    select.sample(range(len(sessions)), len(sessions) * percent // 100)
                )
                offsets = [
                    0 if i in chosen else shifts[i] for i in range(len(sessions))
                ]
            else:
                check(False, "unknown mode")
            chosen = list(POLICIES if policies is None else policies)
            rng.shuffle(chosen)
            for policy in chosen:
                yield (
                    index,
                    rep,
                    mode,
                    policy,
                    schedule(policy, sessions, coeff, offsets, order),
                )
                index += 1


def execute(args):
    out = args.out.resolve()
    items = read(args.library / "models.csv")
    check(
        digest(args.library / "models.csv") == digest(HERE / "models.csv"),
        "catalogue mismatch",
    )
    mapping = placement(items)
    sessions = make_sessions(items, mapping)
    paths = [args.dutch / "cells.bin", args.dutch / "dgm/cells.bin"]
    paths.extend(args.library / (x["model"] + ".bin") for x in items[2:])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, sha in enumerate(pool.map(digest, paths)):
            check(sha == items[i]["sha256"], paths[i])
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
                HERE / "experiment.py",
                Path(__file__),
                args.worker,
            )
        )
        + "\n"
    )
    with (out / "placement.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["user", "model", "first", "second"])
        for i, row in enumerate(items):
            writer.writerow([i, row["model"], *mapping[i]])
    with (out / "sessions.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["session", "model", "gpu"])
        for row in sessions:
            writer.writerow([row["session"], row["model"], row["gpu"]])

    def wait_for(message):
        for gpu, worker in enumerate(workers):
            response = worker.stdout.readline().strip()
            check(response == message, (gpu, response, message))

    workers = []
    try:
        for gpu in GPUS:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PARALLEL_LISTS="1")
            worker = subprocess.Popen(
                [args.worker.resolve(), out / str(gpu), TRACE],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            workers.append(worker)
            local = [i for i in mapping if gpu in mapping[i]]
            print(len(items), len(local), file=worker.stdin)
            for i in local:
                row = items[i]
                single = int(row["source"] in ("BEM", "OMM", "USM"))
                print(
                    i,
                    row["model"],
                    row["quads"],
                    single,
                    json.dumps(str(paths[i].resolve()), ensure_ascii=False),
                    file=worker.stdin,
                )
            worker.stdin.flush()
        wait_for("loaded")
        print("All replicas loaded and checked.", flush=True)
        for worker in workers:
            print("calibrate", file=worker.stdin, flush=True)
        wait_for("calibrated")
        coeff = coefficients(out, items, mapping)
        with (out / "bindings.csv").open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "block",
                    "round",
                    "mode",
                    "policy",
                    "gpu",
                    "session",
                    "user",
                    "method",
                    "shift",
                ]
            )
            for index, rep, mode, policy, assignments in plans(
                sessions,
                coeff,
                args.reps,
                args.modes.split(",") if args.modes else None,
                args.policies.split(",") if args.policies else None,
            ):
                for gpu, worker in enumerate(workers):
                    print(index, len(assignments[gpu]), rep, file=worker.stdin)
                    for session, model, method, phase in assignments[gpu]:
                        writer.writerow(
                            [
                                index,
                                rep,
                                mode,
                                policy,
                                gpu,
                                session,
                                model,
                                METHODS[method],
                                phase,
                            ]
                        )
                        print(model, method, phase, file=worker.stdin)
                    worker.stdin.flush()
                f.flush()
                wait_for(f"ready {index}")
                t0 = time.monotonic_ns() + 200_000_000
                for worker in workers:
                    print(t0, file=worker.stdin, flush=True)
                wait_for(f"done {index}")
                print(index, rep, mode, policy, "done", flush=True)
        for worker in workers:
            print(-1, file=worker.stdin, flush=True)
        for worker in workers:
            check(worker.wait() == 0, "worker error")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
            worker.wait()
    for path in sorted(out.glob("*.csv")):
        if (
            path.name == "placement.csv"
            or path.name == "sessions.csv"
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
    cli.add_argument("--reps", type=int, default=3)
    cli.add_argument("--modes", help="comma-separated together,mixed")
    cli.add_argument("--policies", help="comma-separated policy names")
    execute(cli.parse_args())
