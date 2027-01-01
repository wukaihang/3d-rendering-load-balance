"""Frozen workloads for Chapter 4. No test frame time enters the work generator."""

import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CH4 = HERE.parents[1]
ROOT = CH4.parent
RESULTS = CH4 / "results" / "supplement"
CALIBRATION = RESULTS / "calibration130"
CATALOG = CH4 / "src" / "model-library" / "models.csv"
sys.path.insert(0, str(HERE.parent / "model-library-31"))

from experiment import GPUS, LENGTH, METHODS, TRACE, check, digest, placement, read
from rolling import MODES, costs, layout, phases, sources

FRAMES = 180
MAIN = ("key", "immediate", "rolling")
BASE = "full"
FAMILIES = ("cross", "basin", "catalog")
COARSE = list(range(62, 191, 16))
PROTOCOLS = {
    # first seed, repetitions, number of frames, synchronization levels
    "duration": (88001, 20, 180, ["mixed", "sync75", "together"]),
    "margin": (92001, 20, 180, ["sync75", "together"]),
    "margin-long": (92101, 20, 3600, ["sync75"]),
    "cross": (91001, 20, 180, ["sync75", "together"]),
    "basin": (91001, 20, 180, ["sync75", "together"]),
    "catalog": (91001, 20, 180, ["sync75", "together"]),
    "coarse": (89001, 10, 180, ["sync75"]),
    "fine": (89001, 10, 180, ["sync75"]),
    "boundary": (90001, 20, 180, ["sync75"]),
    "capacity": (90101, 60, 3600, ["sync75"]),
}
SIZES = {"cross": 58, "basin": 52, "catalog": 260}


def protocol(study, sizes=None):
    first, count, steps, modes = PROTOCOLS[study]
    if study in ("fine", "boundary", "capacity"):
        check(sizes and sorted(set(sizes)) == sizes, "provide sorted, distinct sizes")
        check(min(sizes) >= 31, "at least one user per model")
        check(study != "capacity" or len(sizes) == 1, "one confirmation size")
    else:
        check(not sizes, "this study fixes its sizes")
        sizes = COARSE if study == "coarse" else [SIZES.get(study, 62)]
    return {
        "study": study,
        "first_seed": first,
        "seeds": count,
        "steps": steps,
        "modes": modes,
        "sizes": sizes,
    }


def measurement_sources():
    paths = [
        HERE / name
        for name in (
            "design.py",
            "measure.py",
            "render.cuh",
            "session.cuh",
            "worker.cu",
        )
    ]
    paths += [CATALOG, *sorted(CALIBRATION.glob("*"))]
    return {**sources(), **{str(p.relative_to(ROOT)): digest(p) for p in paths}}


@lru_cache
def catalog():
    items = read(CATALOG)
    check(
        len(items) == 130
        and items[:31] == read(HERE.parent / "model-library-31" / "models.csv"),
        "unexpected catalog",
    )
    check(len({r["sha256"] for r in items}) == 130, "duplicate geometry")
    return items


def is_single(model):
    return catalog()[model]["source"] in ("OMM", "USM", "BEM")


def geomol_columns(lo, hi):
    return [
        i for i in range(2, 31) if lo <= int(catalog()[i]["model"].split("_")[1]) <= hi
    ]


def disjoint(i, j):
    a, b = catalog()[i], catalog()[j]
    if i < 2 or j < 2:
        return i != j
    for axis, length in (("sw_x", "width"), ("sw_y", "height")):
        x, y = float(a[axis]), float(b[axis])
        if x + 10 * (int(a[length]) - 1) < y or y + 10 * (int(b[length]) - 1) < x:
            return True
    return False


def targets(study):
    if study == "cross":
        return list(range(2, 31))
    if study == "basin":
        return geomol_columns(6, 10)
    return list(range(130 if study == "catalog" else 31))


def donors(study, target):
    if study == "cross":
        candidates = [0, 1]
    elif study == "basin":
        candidates = geomol_columns(0, 4)
    else:
        candidates = [i for i in range(31) if disjoint(i, target)]
    check(
        candidates and all(disjoint(i, target) for i in candidates), "spatial overlap"
    )
    return candidates


@lru_cache
def catalog_costs():
    """Validate all P1 observations, then form the 30- and 180-frame estimates."""
    names = [
        "environment.txt",
        "placement.csv",
        *(f"{g}.calibration.csv.gz" for g in GPUS),
    ]
    check(
        (CALIBRATION / "SHA256SUMS").read_text().splitlines()
        == [f"{digest(CALIBRATION / name)}  {name}" for name in names],
        "calibration hashes",
    )
    env = (CALIBRATION / "environment.txt").read_text()
    for path in (
        TRACE,
        CATALOG,
        CATALOG.with_name("library.cu"),
        CATALOG.with_name("experiment.py"),
    ):
        check(f"{digest(path)}  {path.name}" in env, f"calibration input {path.name}")
    items = catalog()
    mapping = placement(items)
    placement_rows = read(CALIBRATION / "placement.csv")
    check(len(placement_rows) == len(items), "missing calibration replica")
    for i, row in enumerate(placement_rows):
        check(
            list(row.values()) == [str(i), items[i]["model"], *map(str, mapping[i])],
            "calibration replica mismatch",
        )
    observed = defaultdict(list)
    for g in GPUS:
        rows = read(CALIBRATION / f"{g}.calibration.csv.gz")
        wanted = {
            (items[i]["model"], method, t)
            for i, cards in mapping.items()
            if g in cards
            for method in METHODS
            for t in range(FRAMES)
        }
        for r in rows:
            t, ms = int(r["frame"]), float(r["ms"])
            key = (r["model"], r["method"], t)
            check(key in wanted and math.isfinite(ms) and ms > 0, "bad P1 input")
            wanted.remove(key)
            for n in (30, 180):
                if t < n:
                    observed[n, *key[:2], t % LENGTH == 0].append(ms)
        check(not wanted, f"incomplete P1 GPU {g}")
    return {
        (n, i): tuple(
            statistics.mean(observed[n, item["model"], method, start])
            for method in METHODS
            for start in (True, False)
        )
        for n in (30, 180)
        for i, item in enumerate(items)
    }


@lru_cache
def main_costs():
    return costs(catalog()[:31])


@lru_cache
def parameters(study):
    if study not in FAMILIES:
        c = main_costs()
        return {(BASE, i): c[i, 0] + c[i, 1] for i in targets(study)}
    c = catalog_costs()
    output = {}
    for i in targets(study):
        output[BASE, i] = c[180, i]
        if study == "catalog" and not is_single(i):
            output["source", i] = output["short", i] = c[180, i]
            continue
        output["short", i] = c[30, i]
        src = donors(study, i)
        output["source", i] = tuple(
            statistics.mean(c[180, j][k] for j in src) for k in range(4)
        )
    return output


def price_rows(study):
    rows = []
    for (profile, model), values in sorted(parameters(study).items()):
        if profile == "source" and (study != "catalog" or is_single(model)):
            training = donors(study, model)
        else:
            training = [model]
        rows.append(
            {
                "profile": profile,
                "model": model,
                "train": "|".join(map(str, training)),
                "key_start": values[0],
                "key_update": values[1],
                "table_start": values[2],
                "table_update": values[3],
            }
        )
    return rows


@lru_cache
def balanced():
    return layout(catalog()[:31], main_costs(), "balanced")


def bindings(config):
    """Keep inactive copies warm. The eligible models and binding order are fixed."""
    study, total = config["study"], max(config["sizes"])
    models = targets(study)
    if study in FAMILIES:
        geometric = placement([catalog()[i] for i in models])
        mapping = {i: geometric[k] for k, i in enumerate(models)}
    else:
        mapping = balanced()
    sessions = []
    if study == "catalog":
        assigned = [0] * 4
        second = []
        for i in models:
            g, h = sorted(mapping[i], key=lambda j: (assigned[j], j))
            assigned[g] += 1
            sessions.append((i, g))
            second.append((i, h))
        sessions += second
    else:
        sessions = [(i, g) for i in models for g in mapping[i]]
        if study == "basin":
            sessions *= 2
        if total > len(sessions):
            coeff = main_costs()
            work = [sum(coeff[i, 0][0] for i, j in sessions if g == j) for g in GPUS]
            rng = random.Random(20270104)
            while len(sessions) < total:
                order = models.copy()
                rng.shuffle(order)
                for i in order[: total - len(sessions)]:
                    g = min(mapping[i], key=lambda j: (work[j], j))
                    sessions.append((i, g))
                    work[g] += coeff[i, 0][0]
    check(len(sessions) >= total, "not enough private states")
    return [{"session": s, "model": i, "gpu": g} for s, (i, g) in enumerate(sessions)]


@dataclass(frozen=True)
class Trial:
    seed: int
    mode: str
    users: int
    workload: str = "d15"
    policy: str = "rolling"
    profile: str = BASE
    margin: int = 6


def conditions(study, seed, mode, users):
    if study == "duration":
        for workload in ("d5", "d15", "d30", "d90", "variable"):
            yield [Trial(seed, mode, users, workload, p) for p in MAIN]
    elif study in ("margin", "margin-long"):
        yield [
            Trial(seed, mode, users, policy=p, margin=m)
            for m in (0, 2, 4, 6, 8)
            for p in ("rolling", "no_feedback")
        ]
    elif study in FAMILIES:
        loads = (
            (("d15", 130), ("d15", 260), ("wave", 260))
            if study == "catalog"
            else (("d15", users),)
        )
        for load, n in loads:
            yield [Trial(seed, mode, n, load, p) for p in MAIN] + [
                Trial(seed, mode, n, load, profile=profile)
                for profile in ("short", "source")
            ]
    else:
        yield [Trial(seed, mode, users, policy=p) for p in MAIN]


def trials(config):
    first = config["first_seed"]
    for seed in range(first, first + config["seeds"]):
        rng = random.Random(seed ^ 0xC412)
        groups = [
            group
            for mode in config["modes"]
            for n in config["sizes"]
            for group in conditions(config["study"], seed, mode, n)
        ]
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
            yield from group


def lengths(trial):
    if trial.workload == "variable":
        segments = [5] * 9 + [15, 30, 90]
        random.Random(trial.seed ^ 0x5E61).shuffle(segments)
        return segments
    d = LENGTH if trial.workload == "wave" else int(trial.workload[1:])
    return [d] * (FRAMES // d)


def views(segments):
    return [j % 2 for j, d in enumerate(segments) for _ in range(d)]


@dataclass(frozen=True)
class Visit:
    shift: int
    start: int
    stop: int


def visits(config, trial):
    """A start of zero marks an already resident user with pre-roll history."""
    seed, n = trial.seed, trial.users
    study, steps = config["study"], config["steps"]
    if study == "duration":
        rng = random.Random(seed)
        common = [rng.randrange(LENGTH) for _ in range(n)]
        synchronized = rng.sample(range(n), n * MODES[trial.mode] // 100)
        width = FRAMES if trial.workload == "variable" else lengths(trial)[0]
        if width != LENGTH:
            rng = random.Random(seed ^ 0x580D)
            common = [rng.randrange(width) for _ in range(n)]
        for idx in synchronized:
            common[idx] = 0
    elif study in ("coarse", "fine", "boundary", "capacity"):
        common = phases(seed, "sync75", 62)
        rng = random.Random(seed ^ 0xA406)
        while len(common) < n:
            tail = [0, 0, 0, rng.randrange(LENGTH)]
            rng.shuffle(tail)
            common.extend(tail)
        common = common[:n]
    elif study == "catalog":
        common = phases(seed, trial.mode, 130)
        if n == 260:
            common.extend(phases(seed ^ 0x3351, trial.mode, 130))
    else:
        common = phases(seed, trial.mode, n)
    result = [Visit(x, 0, steps) for x in common]
    if trial.workload == "wave":
        rng = random.Random(seed ^ 0xC447)
        for i in range(130, 260):
            start = rng.randint(1, 90)
            result[i] = Visit(0, start, start + 90)
    return result
