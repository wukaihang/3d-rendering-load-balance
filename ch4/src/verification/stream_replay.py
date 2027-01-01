"""Replay four admission policies on pre-generated streams of REGIS requests."""

import argparse
import json
import random
from pathlib import Path

from joint_replay import HERE, ROOT, digest, measure, require

SEEDS = range(86001, 86021)
MODES = ("warm", "pool17", "warm16", "pool16")
COUNT = 360
LIFETIME = 35
TICKS = COUNT // 2 + LIFETIME - 1


def schedule():
    for seed in SEEDS:
        rng = random.Random(seed)
        views = tuple(rng.randrange(4) for _ in range(COUNT))
        for mode in rng.sample(MODES, len(MODES)):
            yield seed, mode, views


def instructions(trials):
    command = [str(len(trials))]
    manifest = [["block", "seed", "mode", "views_by_arrival"]]
    for block, (seed, mode, views) in enumerate(trials):
        command.append(" ".join(map(str, (block, seed, MODES.index(mode), *views))))
        manifest.append([block, seed, mode, "".join(map(str, views))])
    return "\n".join(command) + "\n", manifest


def stream_sources():
    names = ("stream_replay.cu", "stream_replay.py", "focal_online.cu")
    return {str((HERE / name).relative_to(ROOT)): digest(HERE / name) for name in names}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--library", type=Path, default=ROOT / "runs/region-library-31")
    args = cli.parse_args()
    before = stream_sources()
    measure(args, *instructions(list(schedule())))
    require(stream_sources() == before, "stream sources changed during replay")
    config = args.folder / "config.json"
    info = json.loads(config.read_text())
    info["sources"].update(before)
    config.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
