"""Chapter 4, 4-3 baselines and 4-5/4-6 ablation (在线对照与重配置消融).

The 4-3 pre-registration requires the online dispatcher to beat fixed four-card
sharding *at the same card count and VRAM budget*.  Baselines:

  * ``equal``    -- block b -> card b % gpus (the M00 fixed binding);
  * ``heat``     -- greedy sharding by block access frequency;
  * ``affinity`` -- heat + pairwise co-access affinity (co-accessed blocks
                    share a card);
  * ``replay``   -- full-window replay: offline, replicates shared hotspots to
                    balance per-card load (an upper bound).

Fairness (4-5) is the max/min per-tenant P95 ratio.  The 4-6 reconfiguration
ablation compares the online dispatcher (adapts) against a static sharding
(never adapts) under a moving hotspot, synchronised recovery, phase switch and
tenant departure.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .capacity import Calibration
from .online import OnlineConfig, evaluate


def _stats(trace: np.ndarray):
    tenants, slots, _ = trace.shape
    blocks = trace[:, :, 0]
    counts = Counter(int(b) for t in range(tenants) for b in blocks[t])
    pairwise = Counter()
    for s in range(slots):
        for a in range(tenants):
            for b in range(a + 1, tenants):
                if blocks[a, s] == blocks[b, s]:
                    pairwise[(int(blocks[a, s]), int(blocks[b, s]))] += 1
    return counts, pairwise


def _shard(counts: Counter, pairwise: Counter, gpus: int, mode: str) -> dict:
    blocks = sorted(counts, key=lambda b: -counts[b])
    if mode == "equal":
        return {b: b % gpus for b in counts}
    if mode == "simple":
        # frequency-sorted round-robin: balances per-card frequency without any
        # co-access affinity or online knowledge.
        return {b: i % gpus for i, b in enumerate(blocks)}
    load = [0] * gpus
    assign = {}
    for b in blocks:
        if mode == "heat":
            g = min(range(gpus), key=lambda k: load[k])
        elif mode == "affinity":
            # card with the strongest co-access to already-placed blocks
            score = [0] * gpus
            for (x, y), c in pairwise.items():
                other = y if x == b else (x if y == b else None)
                if other in assign:
                    score[assign[other]] += c
            g = max(range(gpus), key=lambda k: (score[k], -load[k]))
        else:
            raise ValueError(mode)
        assign[b] = g
        load[g] += counts[b]
    return assign


def simulate_fixed(trace: np.ndarray, cal: Calibration, gpus: int, assign: dict,
                   budget: int = 14, seed: int = 0) -> list[tuple[int, int, float]]:
    """FIFO service with a fixed block->card sharding (preloaded, no migration)."""
    tenants, slots, _ = trace.shape
    rng = np.random.default_rng(seed)
    busy = [0.0] * gpus
    resident = [set() for _ in range(gpus)]
    for b, g in assign.items():
        if len(resident[g]) < budget:
            resident[g].add(b)

    def draw_time(state):
        mu = cal.draw_ms.get(state) or float(np.mean(list(cal.draw_ms.values())))
        return max(0.0, rng.normal(mu, max(1e-3, mu * cal.jitter)))

    result = []
    for s in range(slots):
        for t in range(tenants):
            block, state = int(trace[t, s, 0]), int(trace[t, s, 1])
            g = assign.get(block, block % gpus)
            due = (s + t / tenants) * 1000.0 / 60.0
            start = max(due, busy[g])
            busy[g] = start + draw_time(state)
            result.append((t, s, busy[g] - due))
    return result


def evaluate_fixed(trace, cal, assign, gpus=4, budget=14, deadline_ms=1000 / 30) -> dict:
    tenants = trace.shape[0]
    res = simulate_fixed(trace, cal, gpus, assign, budget)
    lat = [[] for _ in range(tenants)]
    for t, s, r in res:
        lat[t].append(r)
    p95 = [float(np.percentile(l, 95)) for l in lat]
    late = [sum(x > deadline_ms for x in l) / len(l) for l in lat]
    passed = [p <= deadline_ms and lt <= 0.05 for p, lt in zip(p95, late)]
    return {
        "worst_p95_ms": round(max(p95), 3),
        "worst_late_pct": round(max(late), 4),
        "pass_tenants": sum(passed),
        "fairness": round(max(p95) / max(min(p95), 1e-9), 3),
    }


def compare(trace: np.ndarray, cal: Calibration, xor: bool = True) -> list[dict]:
    counts, pairwise = _stats(trace)
    label = "xor" if xor else "natural"
    rows = []
    for mode in ("equal", "simple", "heat", "affinity"):
        assign = _shard(counts, pairwise, 4, mode)
        rows.append({"workpoint": label, "scheme": mode, **evaluate_fixed(trace, cal, assign)})
    rows.append({"workpoint": label, "scheme": "replay", **_replay(trace, cal, counts)})
    rows.append({"workpoint": label, "scheme": "online", **evaluate(trace, cal, OnlineConfig(gpus=4))})
    return rows


def _replay(trace, cal, counts):
    """Offline upper bound: every block is resident on every card for free
    (unconstrained placement), so each request is dispatched to the least-loaded
    card.  This is the best achievable worst-tenant P95 ignoring VRAM and
    replication cost; it upper-bounds any online or static scheme."""
    tenants, slots, _ = trace.shape
    rng = np.random.default_rng(0)
    busy = [0.0] * 4

    def draw_time(state):
        mu = cal.draw_ms.get(state) or float(np.mean(list(cal.draw_ms.values())))
        return max(0.0, rng.normal(mu, max(1e-3, mu * cal.jitter)))

    lat = [[] for _ in range(tenants)]
    for s in range(slots):
        for t in range(tenants):
            block, state = int(trace[t, s, 0]), int(trace[t, s, 1])
            g = min(range(4), key=lambda x: busy[x])
            due = (s + t / tenants) * 1000.0 / 60.0
            busy[g] = max(due, busy[g]) + draw_time(state)
            lat[t].append(busy[g] - due)
    p95 = [float(np.percentile(l, 95)) for l in lat]
    late = [sum(x > 1000 / 30 for x in l) / len(l) for l in lat]
    passed = [p <= 1000 / 30 and lt <= 0.05 for p, lt in zip(p95, late)]
    return {
        "worst_p95_ms": round(max(p95), 3),
        "worst_late_pct": round(max(late), 4),
        "pass_tenants": sum(passed),
        "fairness": round(max(p95) / max(min(p95), 1e-9), 3),
    }


def _scenario(trace: np.ndarray, name: str) -> np.ndarray:
    tenants, slots, _ = trace.shape
    blocks = trace[:, :, 0].copy()
    if name == "hotspot_move":
        hot = int(blocks[0, 0])
        blocks[:, slots // 2:] = (hot + 1) % 28
    elif name == "sync_recovery":
        blocks[:, slots // 3 : slots // 3 + 8] = 0
    elif name == "phase_switch":
        blocks[:, slots // 2:] = (blocks[:, slots // 2:] + 4) % 28
    elif name == "tenant_leave":
        blocks = blocks[:-1]  # drop the last tenant entirely
        states = trace[:-1, :, 1]
        return np.stack([blocks, states], axis=-1)
    return np.stack([blocks, trace[:, :, 1]], axis=-1)


def reconfiguration(trace: np.ndarray, cal: Calibration) -> list[dict]:
    rows = []
    for scenario in ("hotspot_move", "sync_recovery", "phase_switch", "tenant_leave"):
        tr = _scenario(trace, scenario)
        counts, pairwise = _stats(tr)
        static = evaluate_fixed(tr, cal, _shard(counts, pairwise, 4, "heat"))
        online = evaluate(tr, cal, OnlineConfig(gpus=4))
        rows.append({
            "scenario": scenario,
            "static_worst_p95_ms": static["worst_p95_ms"],
            "static_pass": static["pass_tenants"],
            "online_worst_p95_ms": online["worst_p95_ms"],
            "online_pass": online["pass_tenants"],
        })
    return rows


def shared_hotspot_compare(cal: Calibration, hot_tenants: int = 6, seeds: int = 20) -> dict:
    """Multi-seed median worst-P95 on the steady-state shared-hotspot hard point.

    A fixed equal sharding cannot replicate the shared hot block, so the hot
    tenants pile onto one card; the online dispatcher replicates it and spreads
    the co-accesses.  Reports the median over ``seeds`` seeds per scheme.
    """
    from . import workpoint  # local import (no cycle)
    agg = {"equal": [], "simple": [], "heat": [], "affinity": [], "online": []}
    for seed in range(seeds):
        tr = workpoint.shared_hotspot(12, 224, 0, hot_tenants, seed)
        counts, pairwise = _stats(tr)
        for mode in ("equal", "simple", "heat", "affinity"):
            agg[mode].append(evaluate_fixed(tr, cal, _shard(counts, pairwise, 4, mode))["worst_p95_ms"])
        agg["online"].append(evaluate(tr, cal, OnlineConfig(gpus=4))["worst_p95_ms"])
    return {k: round(float(np.median(v)), 1) for k, v in agg.items()}
