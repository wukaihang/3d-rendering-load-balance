"""Real-time GPU replay for Chapter 4. All output directories are created fresh."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import design as d


def geometry_paths(models, dutch, library):
    items = d.catalog()
    paths = {
        i: (
            dutch / "cells.bin"
            if i == 0
            else dutch / "dgm/cells.bin"
            if i == 1
            else library / (items[i]["model"] + ".bin")
        )
        for i in models
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, sha in zip(paths, pool.map(d.digest, paths.values()), strict=True):
            d.check(sha == items[i]["sha256"], f"changed geometry: {paths[i]}")
    return paths


def environment(worker):
    cards = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    records = list(csv.reader(cards.splitlines(), skipinitialspace=True))
    d.check(
        len(records) == 4
        and all(
            int(row[0]) == i and int(row[2]) < 100 for i, row in enumerate(records)
        ),
        "expected four idle GPUs",
    )
    return {
        "binary": d.digest(worker),
        "cards": records,
        "compiler": subprocess.check_output(["nvcc", "--version"], text=True),
    }


def write_rows(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def send(w, *values):
    print(*values, file=w.stdin, flush=True)


def expect(w, message):
    actual = w.stdout.readline().strip()
    d.check(actual == message, (message, actual, w.poll()))


@contextmanager
def workers(worker, out, *extra):
    processes = []
    try:
        for g in d.GPUS:
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(g), PARALLEL_LISTS="1")
            w = subprocess.Popen(
                [worker.resolve(), out / str(g), d.TRACE, *extra],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env=env,
                text=True,
            )
            processes.append(w)
        yield processes
        for w in processes:
            send(w, -1)
        for w in processes:
            d.check(w.wait() == 0, "worker did not shut down normally")
    finally:
        for w in processes:
            if w.poll() is None:
                w.terminate()
            w.wait()


def start(workers, block):
    for w in workers:
        expect(w, f"ready {block}")
    epoch = time.monotonic_ns() + 100_000_000
    for w in workers:
        send(w, epoch)
    result = {"t0_ns": epoch}
    for g, w in enumerate(workers):
        tokens = w.stdout.readline().split()
        d.check(
            len(tokens) == 3 and tokens[:2] == ["done", str(block)],
            ("worker failed", tokens),
        )
        result[f"gpu{g}"] = int(tokens[2])
    return result


def pack(out, block, labels):
    path = out / f"{block:04d}.zip"
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for g in d.GPUS:
            for label in labels:
                raw = out / f"{g}.{label}.csv"
                archive.write(raw, raw.name)
    return d.digest(path)


def setup(args, config, sessions):
    models = sorted({s["model"] for s in sessions})
    paths = geometry_paths(models, args.dutch, args.library)
    config.update(environment(args.worker), sources=d.measurement_sources())
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    write_rows(args.out / "sessions.csv", sessions)
    write_rows(args.out / "prices.csv", d.price_rows(config["study"]))
    return paths


def block_row(config, block, trial):
    visits = d.visits(config, trial)
    return {
        "block": block,
        **asdict(trial),
        "segments": "|".join(map(str, d.lengths(trial))),
        "zero": sum(v.shift == 0 and not v.start for v in visits),
        "arrivals": sum(v.start > 0 for v in visits),
    }


def previous_rows(out, original, config, jobs):
    """Keep complete seeds only. Never change the interrupted directory."""
    if not original:
        return []
    prev = json.loads((original / "config.json").read_text())
    d.check(config == prev, "changed run configuration")
    for name in ("sessions.csv", "prices.csv", *(f"{g}.inventory.csv" for g in d.GPUS)):
        d.check(d.digest(out / name) == d.digest(original / name), f"changed {name}")
    rows = d.read(original / "blocks.csv")
    width = len(jobs) // config["seeds"]
    d.check(0 <= len(rows) < len(jobs), "already finished")
    kept = rows[: len(rows) // width * width]
    for b, row in enumerate(kept):
        for k, v in block_row(config, b, jobs[b]).items():
            d.check(row[k] == str(v), f"changed previous block {b}")
        src = original / f"{b:04d}.zip"
        d.check(d.digest(src) == row["sha256"], src)
        shutil.copyfile(src, out / src.name)
    (out / "continuation.json").write_text(
        json.dumps(
            {
                "source": original.name,
                "kept": len(kept),
                "completed": len(rows),
                "source_index": d.digest(original / "blocks.csv"),
            },
            indent=2,
        )
        + "\n"
    )
    return kept


def load_sessions(processes, local, paths):
    for w, roster in zip(processes, local, strict=True):
        send(w, len(roster))
        for s in roster:
            i = s["model"]
            item = d.catalog()[i]
            send(
                w,
                s["session"],
                item["model"],
                item["quads"],
                int(d.is_single(i)),
                json.dumps(str(paths[i].resolve()), ensure_ascii=False),
            )
    for w in processes:
        expect(w, "loaded")


def execute(args):
    config = d.protocol(args.study, args.sizes)
    if args.pilot:
        config.update(pilot=True, seeds=1, modes=["sync75"], first_seed=95001)
    sessions = d.bindings(config)
    paths = setup(args, config, sessions)
    prices = d.parameters(args.study)
    local = [[s for s in sessions if s["gpu"] == g] for g in d.GPUS]
    jobs = list(d.trials(config))
    with workers(args.worker, args.out) as processes:
        load_sessions(processes, local, paths)
        print(
            args.study,
            "pixel checks complete",
            len(sessions),
            "sessions",
            len(jobs),
            "blocks",
            flush=True,
        )
        kept = previous_rows(args.out, args.resume_from, config, jobs)
        fields = [
            *block_row(config, 0, jobs[0]),
            "t0_ns",
            *(f"gpu{g}" for g in d.GPUS),
            "sha256",
        ]
        with (args.out / "blocks.csv").open("x") as index:
            writer = csv.DictWriter(index, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept)
            index.flush()
            for block, trial in enumerate(jobs):
                if block < len(kept):
                    continue
                schedule = d.visits(config, trial)
                segments = d.lengths(trial)
                views = "".join(map(str, d.views(segments)))
                for w, roster in zip(processes, local, strict=True):
                    active = [s for s in roster if s["session"] < trial.users]
                    send(
                        w,
                        block,
                        config["steps"],
                        len(active),
                        trial.seed % trial.users,
                        max(segments),
                        trial.policy,
                        trial.margin,
                        views,
                    )
                    for s in active:
                        sid = s["session"]
                        v = schedule[sid]
                        send(
                            w,
                            sid,
                            v.shift,
                            v.start,
                            v.stop,
                            *prices[trial.profile, s["model"]],
                        )
                times = start(processes, block)
                sha = pack(args.out, block, ("frames", "ticks"))
                writer.writerow(
                    {**block_row(config, block, trial), **times, "sha256": sha}
                )
                index.flush()
                print(block + 1, "/", len(jobs), trial, flush=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=d.PROTOCOLS)
    cli.add_argument("out", type=Path)
    cli.add_argument("--sizes", type=int, nargs="+")
    cli.add_argument("--worker", type=Path, default=d.ROOT / "runs/ch4-supplement")
    cli.add_argument("--dutch", type=Path, default=Path("/tmp/ch3"))
    cli.add_argument("--library", type=Path, default=d.ROOT / "runs/region-library")
    cli.add_argument("--resume-from", type=Path)
    cli.add_argument(
        "--pilot", action="store_true", help="one development seed, sync75 only"
    )
    return cli


if __name__ == "__main__":
    execute(parser().parse_args())
