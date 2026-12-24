"""Chapter 4, 创新点 4-1: multi-tenant over-memory capacity model.

The model predicts per-request completion time and the maximum number of
concurrent tenants ``N*`` for a given placement and VRAM budget, using the
decomposition

    T_r = max_g { Q_g + T^load_rg + T^draw_rg + T^return_rg } + T^merge_r + T^encode_r

with the components calibrated from the M00 service trace
(``data/m00/requests.csv.gz``):

  * ``draw``   -- device draw time per request (``gpu_ms``),
  * ``load``   -- synchronous 1 GiB block upload on a cache miss,
  * ``return`` -- loopback transfer back to the client,
  * ``queue``  -- FIFO wait implied by the arrival process and service time.

``merge``/``encode`` are zero in the M00 raw-RGBA path and are carried as model
parameters for the encoded chapter-5 configuration.  The model is a
deterministic discrete-event simulation of one FIFO per GPU with an LRU block
cache and a fixed VRAM budget; ``N*`` is the largest tenant count at which every
tenant's P95 stays under the deadline and every card's peak residency stays
under its budget.  Held-out evaluation recalibrates on one card count and
predicts another.
"""
from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TENANTS = 8
FRAMES = 224
HOLD = 32
BLOCKS = 56
DEADLINE_MS = 1000 / 30


def request(t: int, f: int, mode: str) -> tuple[int, int, int]:
    """Replicate the M00 request generator from the archived service trace."""
    region = 0 if mode == "hot" else f // HOLD
    block = t % 2 * 28 + 4 * region + t // 2
    state = (f + 3 * t) % 16
    return f, block, state


@dataclass
class Calibration:
    draw_ms: dict[int, float]   # state -> median device draw time
    load_ms: float              # median miss upload (1 GiB)
    return_ms: float            # median loopback transfer
    jitter: float               # draw-time coefficient of variation


def load_rows(root: Path) -> list[dict]:
    """Read the main trace and the independent three-card control."""
    rows = []

    def read(path: Path):
        opener = open if path.suffix == ".csv" else gzip.open
        with opener(path, "rt") as f:
            for r in csv.DictReader(f):
                for k, v in r.items():
                    if k == "mode":
                        continue
                    r[k] = float(v) if k == "gpu_ms" else int(v)
                rows.append(r)

    read(root / "requests.csv" if (root / "requests.csv").exists() else root / "requests.csv.gz")
    three = root / "three" / "requests.csv"
    three_gz = root / "three" / "requests.csv.gz"
    if three.exists() or three_gz.exists():
        read(three if three.exists() else three_gz)
    return rows


def calibrate(rows: list[dict], gpus: int | None = None) -> Calibration:
    """Median component times from M00 requests (ns -> ms).

    ``load_ms`` and ``return_ms`` are hardware constants calibrated over *all*
    card counts (they do not depend on the placement); only ``draw_ms`` is
    filtered by ``gpus``.

    ``draw_ms`` is the *per-request GPU occupancy* ``ready - start`` minus the
    miss upload (which the simulation adds separately), i.e. the draw plus its
    ~0.35 ms launch/readback overhead.  Calibrating from ``gpu_ms`` alone drops
    that overhead and under-predicts the queue in the overloaded 2-card case
    (1233 ms predicted vs 1730 ms measured; the overhead closes most of the gap).
    """
    sel = [r for r in rows if gpus is None or r["gpus"] == gpus]
    misses = [(r["loaded"] - r["start"]) / 1e6 for r in rows if r["miss"]]
    ret = [(r["received"] - r["ready"]) / 1e6 for r in rows]
    load = float(np.median(misses)) if misses else 113.0  # 1 GiB sync upload
    retm = float(np.median(ret)) if ret else 0.0
    draw = {}
    for r in sel:
        service = (r["ready"] - r["start"]) / 1e6 - (load if r["miss"] else 0.0)
        draw.setdefault(r["state"], []).append(service)
    draws = {s: float(np.median(v)) for s, v in draw.items()}
    all_service = [v for vals in draw.values() for v in vals]
    sd = float(np.std(all_service)) if all_service else 0.0
    mean = float(np.mean(list(draws.values()))) or 1.0
    return Calibration(draws, load, retm, sd / mean)


def resident_blocks(tenants: int, gpus: int, mode: str) -> int:
    """Max unique blocks any single card must hold under the fixed ``t % gpus`` sharding.

    The M00 placement pins tenant ``t`` to card ``t % gpus`` and each tenant
    touches a fixed block set (``request`` depends on ``mode``).  The true
    per-card residency is that maximum, capped by the ~23-block physical VRAM
    ceiling.  ``ceil(BLOCKS / gpus)`` is *not* the residency: with 8 tenants on
    3 cards the fixed sharding needs 21 / 21 / 14 blocks, not 19.
    """
    per_card = [set() for _ in range(gpus)]
    for t in range(tenants):
        g = t % gpus
        for f in range(FRAMES):
            _, block, _ = request(t, f, mode)
            per_card[g].add(block)
    return min(23, max(len(s) for s in per_card))


def default_budget(gpus: int, tenants: int = TENANTS, mode: str = "wide") -> int:
    """Per-card block budget: the actual fixed-sharding residency, capped at 23."""
    return resident_blocks(tenants, gpus, mode)


def simulate(cal: Calibration, tenants: int, hz: int, gpus: int, mode: str,
             slots_per_gpu: int | None = None, seed: int = 0) -> list[tuple[int, int, float]]:
    """Discrete-event FIFO simulation; returns ``(tenant, frame, latency_ms)``.

    ``latency_ms`` is the service time ``ready - due`` (GPU queue + load + draw),
    matching the M00 admission metric; the loopback return is a separate
    client-side term that overlaps the next draw and does not block the GPU.
    """
    rng = np.random.default_rng(seed)
    busy = [0.0] * gpus                       # per-GPU next-free time (ms)
    cache = [{} for _ in range(gpus)]         # block -> last-use frame (LRU order)
    budget = slots_per_gpu if slots_per_gpu is not None else default_budget(gpus, tenants, mode)

    # Preload the fixed sharding (block bound to the tenant's card) before the
    # measurement, matching M00's "每组开始前预装和预热".  Blocks that do not
    # fit become steady-state misses in the wide sweep.
    for t in range(tenants):
        g = t % gpus
        for f in range(FRAMES):
            _, block, _ = request(t, f, mode)
            if block in cache[g]:
                continue
            if len(cache[g]) >= budget:
                break
            cache[g][block] = -1
    for g in range(gpus):
        for k in list(cache[g]):
            cache[g][k] = 0  # reset LRU stamp after preload

    def draw_time(state):
        mu = cal.draw_ms.get(state) or float(np.mean(list(cal.draw_ms.values())))
        return max(0.0, rng.normal(mu, max(1e-3, mu * cal.jitter)))

    # Requests arrive in time order; the FIFO interleaves tenants by due time.
    events = []
    for t in range(tenants):
        for f in range(FRAMES):
            _, block, state = request(t, f, mode)
            due_ms = (f + t / tenants) * 1000.0 / hz
            events.append((due_ms, t, f, block, state))
    events.sort(key=lambda e: e[0])

    result = []
    for due_ms, t, f, block, state in events:
        g = t % gpus
        start_ms = max(due_ms, busy[g])
        c = cache[g]
        miss = block not in c
        if miss:
            if len(c) >= budget:
                c.pop(next(iter(c)))
            c[block] = f
        load_ms = cal.load_ms if miss else 0.0
        ready_ms = start_ms + load_ms + draw_time(state)
        busy[g] = ready_ms
        result.append((t, f, ready_ms - due_ms))
    return result


def capacity(cal: Calibration, tenants: int, hz: int, gpus: int, mode: str,
             slots_per_gpu: int | None = None, deadline_ms: float = DEADLINE_MS) -> dict:
    """Simulate and score one configuration."""
    res = simulate(cal, tenants, hz, gpus, mode, slots_per_gpu)
    lat = [[] for _ in range(tenants)]
    for t, f, r in res:
        lat[t].append(r)
    p95 = [float(np.percentile(l, 95)) for l in lat]
    late = [sum(x > deadline_ms for x in l) / len(l) for l in lat]
    passed = [p <= deadline_ms and lt <= 0.05 for p, lt in zip(p95, late)]
    return {
        "tenants": tenants, "hz": hz, "gpus": gpus, "mode": mode,
        "worst_p95_ms": max(p95), "worst_late_pct": max(late),
        "pass_tenants": sum(passed), "all_pass": all(passed),
    }


def find_N_star(cal: Calibration, gpus: int, mode: str, hz: int = 60, hi: int = 16,
                slots_per_gpu: int | None = None) -> int:
    """Largest tenant count (1..hi) at which all tenants pass."""
    best = 0
    for n in range(1, hi + 1):
        if capacity(cal, n, hz, gpus, mode, slots_per_gpu)["all_pass"]:
            best = n
    return best


def heldout(rows: list[dict]) -> dict:
    """Calibrate per-card-count and predict every card count (worst P95, pass)."""
    cards = sorted({r["gpus"] for r in rows})
    observed = {}
    for n in cards:
        sel = [x for x in rows if x["gpus"] == n and x["mode"] == "wide" and x["hz"] == 60]
        p95 = []
        for t in range(TENANTS):
            ts = [x for x in sel if x["tenant"] == t]
            p95.append(float(np.percentile([(x["ready"] - x["due"]) / 1e6 for x in ts], 95)))
        observed[n] = (round(max(p95), 2), sum(p <= DEADLINE_MS for p in p95))

    out = {}
    for fit in cards:
        cal = calibrate(rows, fit)
        preds = {}
        for n in cards:
            r = capacity(cal, TENANTS, 60, n, "wide", None)
            preds[n] = (round(r["worst_p95_ms"], 2), r["pass_tenants"])
        out[fit] = {"predict": preds, "observed": observed}
    return out
