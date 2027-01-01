"""Replay a hotspot on four GPUs with an explicit copy, publish and handoff."""

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import design as d
import measure

ARRIVAL = 30
TAIL = 30
GROUP = 8
SOURCE = 0
TARGET = 2
CHUNK = 64 << 20
DURATIONS = (10, 30, 60, 120, 240)
POLICIES = ("static", "ready", "bulk", "paced")
BYTES = int(d.catalog()[0]["static_bytes"])


def sources():
    files = [Path(__file__).resolve(), d.HERE / "migration.cu"]
    return {
        **d.measurement_sources(),
        **{str(p.relative_to(d.ROOT)): d.digest(p) for p in files},
    }


def protocol(pilot=False):
    return {
        "study": "migration",
        "arrival": ARRIVAL,
        "group": GROUP,
        "tail": TAIL,
        "chunk": CHUNK,
        "durations": list(DURATIONS),
        "policies": list(POLICIES),
        "first_seed": 95002 if pilot else 93001,
        "seeds": 1 if pilot else 20,
        "pilot": pilot,
        "sources": sources(),
    }


def roster():
    sessions = []
    mapping = d.balanced()
    d.check(
        mapping[0] == (SOURCE, 1) and d.catalog()[0]["model"] == "REGIS",
        "hot model layout",
    )
    for model in range(1, 31):
        for gpu in mapping[model]:
            for _ in range(2 if gpu in (0, 1) else 1):
                sessions.append({"session": len(sessions), "model": model, "gpu": gpu})
    for gpu in (SOURCE, 1):
        for _ in range(GROUP):
            sessions.append({"session": len(sessions), "model": 0, "gpu": gpu})
    return sessions


def copies(sessions):
    target = [
        {**s, "gpu": TARGET} for s in sessions if not s["model"] and s["gpu"] == SOURCE
    ]
    return sessions + target


@dataclass(frozen=True)
class Hotspot:
    seed: int
    duration: int
    transfer: str

    @property
    def stop(self):
        return ARRIVAL + self.duration

    @property
    def steps(self):
        return self.stop + TAIL


def jobs(config):
    for seed in range(config["first_seed"], config["first_seed"] + config["seeds"]):
        rng = random.Random(seed ^ 0x7C41)
        durations = list(DURATIONS)
        rng.shuffle(durations)
        for duration in durations:
            policies = list(POLICIES)
            rng.shuffle(policies)
            for policy in policies:
                yield Hotspot(seed, duration, policy)


def visits(sessions, job):
    rng = random.Random(job.seed)
    return [
        d.Visit(rng.randrange(d.LENGTH), 0, job.steps)
        if s["model"]
        else d.Visit(0, ARRIVAL, job.stop)
        for s in sessions
    ]


def block_row(block, job):
    return {
        "block": block,
        "seed": job.seed,
        "duration": job.duration,
        "transfer": job.transfer,
    }


def execute(args):
    out = args.out
    paths = measure.geometry_paths(range(31), args.dutch, args.library)
    config = {**protocol(args.pilot), **measure.environment(args.worker)}
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    sessions = roster()
    placed = copies(sessions)
    local = [[s for s in placed if s["gpu"] == g] for g in d.GPUS]
    prices = d.parameters("migration")
    measure.write_rows(out / "sessions.csv", placed)
    measure.write_rows(out / "prices.csv", d.price_rows("migration"))
    page = out / "handoff.bin"
    page.write_bytes(bytes(4096))
    with measure.workers(args.worker, out, page) as processes:
        measure.load_sessions(processes, local, paths)
        for w in processes:
            measure.send(w, -2)
        for w in processes:
            measure.expect(w, "probed")
        print("Audited all paths; measured idle transfer times", flush=True)
        fields = [
            "block",
            "seed",
            "duration",
            "transfer",
            "t0_ns",
            *(f"gpu{g}" for g in d.GPUS),
            "sha256",
        ]
        with (
            (out / "blocks.csv").open("x") as stream,
            page.open("r+b", buffering=0) as flags,
        ):
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for b, job in enumerate(jobs(config)):
                flags.seek(0)
                flags.write(bytes(8))
                schedule = visits(sessions, job)
                views = "".join(map(str, d.views([d.LENGTH] * 12)))
                for w, local_users in zip(processes, local, strict=True):
                    measure.send(
                        w,
                        b,
                        job.transfer,
                        job.stop,
                        job.steps,
                        len(local_users),
                        job.seed % len(sessions),
                        d.LENGTH,
                        "rolling",
                        6,
                        views,
                    )
                    for s in local_users:
                        sid = s["session"]
                        v = schedule[sid]
                        measure.send(
                            w,
                            sid,
                            v.shift,
                            v.start,
                            v.stop,
                            *prices[d.BASE, s["model"]],
                        )
                times = measure.start(processes, b)
                sha = measure.pack(out, b, ("frames", "ticks", "events"))
                writer.writerow({**block_row(b, job), **times, "sha256": sha})
                stream.flush()
                print(b + 1, job, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--worker", type=Path, default=d.ROOT / "runs/ch4-move")
    cli.add_argument("--dutch", type=Path, default=Path("/tmp/ch3"))
    cli.add_argument("--library", type=Path, default=d.ROOT / "runs/region-library")
    cli.add_argument("--pilot", action="store_true")
    execute(cli.parse_args())
