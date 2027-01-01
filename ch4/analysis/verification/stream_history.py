"""Reproduce the view draws skipped in the 2026-12-31 streaming controls."""

import gzip
import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "verification"))

from joint_replay import DATA, GPUS, catalogue, digest, read, require
from stream_report import COUNT, LIFETIME, allocation

ARCHIVE = DATA / "stream-20261231"
SOURCE = "f27b0cffdad8b679cc5dfe68a4143cb48e9fc585142485c5c88c76311cb2834f"


def draws(seed):
    # Unsigned 64-bit arithmetic from the archived focal_online.cu.
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15
    state = step ^ ((seed * 0xBF58476D1CE4E5B9) & mask)
    while True:
        state = (state + step) & mask
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        yield (z ^ (z >> 31)) % 4


def replay(row, sizes, pooled):
    trace = []
    rng = draws(int(row["seed"]))
    cap = int(row["active_cap"])
    limits = [int(row[f"limit{g}"]) for g in GPUS]
    sessions = []
    admitted = frames = peak = 0
    for t in range(COUNT // 2):
        sessions = [(end, v) for end, v in sessions if end > t]
        for _ in range(2):
            if len(sessions) == cap:
                trace.append(None)
                continue
            v = next(rng)
            trace.append(v)
            counts = Counter(view for _, view in sessions)
            counts[v] += 1
            if pooled:
                fits = counts[v] <= 17
            else:
                used = allocation("warm", counts, sizes)
                fits = all(used[g] <= limits[g] for g in GPUS)
            if fits:
                sessions.append((t + LIFETIME, v))
                admitted += 1
        frames += len(sessions)
        peak = max(peak, len(sessions))
    fields = ("admitted", "rejected", "total_frames", "active_peak")
    require(
        tuple(int(row[k]) for k in fields)
        == (admitted, COUNT - admitted, frames, peak),
        ("legacy schedule", row["seed"], cap),
    )
    return trace


def main():
    sums = "".join(
        f"{digest(path)}  {path.name}\n"
        for path in sorted(ARCHIVE.iterdir())
        if path.name != "SHA256SUMS"
    )
    require(sums == (ARCHIVE / "SHA256SUMS").read_text(), "legacy records")
    source = gzip.decompress((ARCHIVE / "focal_online.cu.gz").read_bytes())
    require(hashlib.sha256(source).hexdigest() == SOURCE, "archived program")
    sizes = [sum(view[0].sizes) // 2 for view in catalogue()["pair"]]
    histories = {}
    for name in ("pool17cap68", "q12cap68", "q12cap65", "q12cap60"):
        rows = read(ARCHIVE / f"online_seeds60_{name}_a2.csv")
        require([int(r["seed"]) for r in rows] == list(range(60)), "missing seed")
        traces = [replay(r, sizes, name.startswith("pool")) for r in rows]
        histories[name] = traces
        print(
            name,
            "seeds with skips, skipped views, seeds without late frames",
            sum(None in t for t in traces),
            sum(t.count(None) for t in traces),
            sum(int(r["late_frames"]) == 0 for r in rows),
        )
    pairs = list(zip(histories["pool17cap68"], histories["q12cap68"], strict=True))
    print(
        "Different seeds, different views among arrivals given a view by both",
        sum(a != b for a, b in pairs),
        sum(
            x != y
            for a, b in pairs
            for x, y in zip(a, b, strict=True)
            if None not in (x, y)
        ),
    )


if __name__ == "__main__":
    main()
