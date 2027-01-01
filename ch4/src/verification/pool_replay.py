"""Generate paired admission trials and run the four-GPU REGIS table pool."""

import argparse
import json
import random
from pathlib import Path
from typing import NamedTuple

from joint_replay import HERE, ROOT, digest, measure, require

RULES = ("fixed", "expanded", "preserve")
OLD = 48
WINDOW = 30
SEGMENT = 90
SIZES = (12, 20, 28)
SEEDS = range(85001, 85021)


class Trial(NamedTuple):
    seed: int
    rule: str
    sizes: tuple[int, ...]
    people: tuple[tuple[int, int], ...]


def schedule():
    for seed in SEEDS:
        rng = random.Random(seed)
        sizes = tuple(rng.sample(SIZES, len(SIZES)))
        people = tuple(
            (u % 4 if u < OLD else rng.randrange(4), rng.randrange(SEGMENT))
            for u in range(OLD + sum(sizes))
        )
        for rule in rng.sample(RULES, len(RULES)):
            yield Trial(seed, rule, sizes, people)


def instructions(trials):
    command = [str(len(trials))]
    manifest = [
        ["block", "seed", "rule", "user", "arrival", "duration", "view", "phase"]
    ]
    for block, (seed, rule, sizes, people) in enumerate(trials):
        command.append(" ".join(map(str, (block, seed, RULES.index(rule), *sizes))))
        events = [(0, 2 * SEGMENT)] * OLD
        for i, size in enumerate(sizes):
            events.extend([(SEGMENT + i * WINDOW, WINDOW)] * size)
        for u, ((view, phase), event) in enumerate(zip(people, events, strict=True)):
            command.append(f"{view} {phase}")
            manifest.append([block, seed, rule, u, *event, view, phase])
    return "\n".join(command) + "\n", manifest


def pool_sources():
    return {
        str(path.relative_to(ROOT)): digest(path)
        for path in (HERE / "pool_replay.py", HERE / "pool_replay.cu")
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--worker", type=Path, required=True)
    cli.add_argument("--library", type=Path, default=ROOT / "runs/region-library-31")
    args = cli.parse_args()
    before = pool_sources()
    # Share the model checks, GPU inventory and capture of the common renderer
    # sources with the static experiment. Record both admission sources as well.
    measure(args, *instructions(list(schedule())))
    require(pool_sources() == before, "admission sources changed during replay")
    config = args.folder / "config.json"
    info = json.loads(config.read_text())
    info["sources"].update(before)
    config.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
