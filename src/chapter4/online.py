"""Chapter 4, 创新点 4-3: contention-aware online sharding and dispatch.

An online decision layer over the FIFO service model.  It observes the request
stream one slot at a time (no future information), maintains a per-GPU LRU block
residency under a fixed VRAM budget, and from a sliding window of *past* block
accesses it (1) marks blocks whose access rate is anomalously high as hot,
(2) proactively replicates a hot block onto an idle card *before* its demand
peaks, and (3) dispatches every request to the least-loaded card that already
hosts its block.  Replication runs in the background (it does not block serving;
only a demand miss on an absent block pays the upload latency).  The objective
is the worst-tenant P95 -- the deliverable capacity -- not the average wait.

Design notes (vs. the earlier version):

  * The heat test is *relative*: a block is hot only when its count in the
    sliding window exceeds ``hot_factor`` times the uniform per-block rate.
    A balanced workload therefore triggers no replication, while a synchronized
    burst (many tenants hitting one block) spikes the rate and is replicated
    before the queue grows.
  * A block's *home* card (``b % gpus``) never evicts its copy, so replication
    cannot thrash the base residency; only replica copies are evicted, LRU first.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .capacity import Calibration


@dataclass
class OnlineConfig:
    gpus: int = 4
    budget: int = 14           # resident blocks per card (home + replicas)
    window: int = 32           # sliding window (slots) for the heat estimate
    hot_factor: float = 2.0    # hot iff rate > hot_factor * uniform per-block rate
    max_replicas: int = 4      # max cards hosting one hot block
    seed: int = 0


def simulate_online(trace: np.ndarray, cal: Calibration, cfg: OnlineConfig) -> tuple[list[tuple[int, int, float]], float]:
    """Run the online dispatcher over a (tenant, slot, 2) block/state trace.

    Returns ``(events, replication_ms)`` with latency measured from the due time
    ``(slot + tenant/N) / 60`` seconds (60 Hz).
    """
    tenants, slots, _ = trace.shape
    n_blocks = int(trace[:, :, 0].max()) + 1
    rng = np.random.default_rng(cfg.seed)
    busy = [0.0] * cfg.gpus
    residency = [dict() for _ in range(cfg.gpus)]   # block -> last-use slot (LRU order)
    home = {b: b % cfg.gpus for b in range(n_blocks)}
    # `window` is measured in *slots*; the deque therefore holds window*tenants
    # block accesses, not `window` accesses.
    recent: deque[int] = deque(maxlen=cfg.window * tenants)
    result = []

    def draw_time(state):
        mu = cal.draw_ms.get(state) or float(np.mean(list(cal.draw_ms.values())))
        return max(0.0, rng.normal(mu, max(1e-3, mu * cal.jitter)))

    def hosts(block):
        return [g for g in range(cfg.gpus) if block in residency[g]]

    def touch(g, block, slot):
        if block in residency[g]:
            residency[g].pop(block)
        residency[g][block] = slot

    def evict_replica(g):
        """Drop the least-recently-used *replica* (non-home) block on card g."""
        for b in list(residency[g]):
            if b != home.get(b):
                residency[g].pop(b)
                return True
        return False

    # Initial home sharding, preloaded before measurement.  The home copy is pinned.
    for b in range(n_blocks):
        g = home[b]
        if len(residency[g]) < cfg.budget:
            residency[g][b] = 0

    replication_ms = 0.0
    uniform_rate = cfg.window * tenants / n_blocks  # accesses per block in a full window
    for s in range(slots):
        # Proactively replicate the current hot blocks (past window only -- no
        # future peek).  Background prefetch: does not block serving.
        heat = Counter(recent)
        hot = [b for b, c in heat.items() if c >= cfg.hot_factor * uniform_rate]
        for block in hot:
            if len(hosts(block)) >= cfg.max_replicas:
                continue
            candidates = [g for g in range(cfg.gpus) if block not in residency[g]]
            if not candidates:
                continue
            g = min(candidates, key=lambda x: busy[x])
            if len(residency[g]) >= cfg.budget and not evict_replica(g):
                continue
            residency[g][block] = s
            replication_ms += cal.load_ms

        for t in range(tenants):
            block, state = int(trace[t, s, 0]), int(trace[t, s, 1])
            recent.append(block)

            hs = hosts(block)
            if hs:
                g = min(hs, key=lambda x: busy[x])
            else:
                # demand miss: load onto the least-loaded card (pay the upload).
                g = min(range(cfg.gpus), key=lambda x: busy[x])
                if len(residency[g]) >= cfg.budget and not evict_replica(g):
                    evict_replica(g)
                touch(g, block, s)
                busy[g] += cal.load_ms
            touch(g, block, s)

            due = (s + t / tenants) * 1000.0 / 60.0
            start = max(due, busy[g])
            ready = start + draw_time(state)
            busy[g] = ready
            result.append((t, s, ready - due))
    return result, replication_ms


def evaluate(trace: np.ndarray, cal: Calibration, cfg: OnlineConfig | None = None,
             deadline_ms: float = 1000 / 30) -> dict:
    cfg = cfg or OnlineConfig()
    tenants = trace.shape[0]
    res, replication_ms = simulate_online(trace, cal, cfg)
    lat = [[] for _ in range(tenants)]
    for t, s, r in res:
        lat[t].append(r)
    p95 = [float(np.percentile(l, 95)) for l in lat]
    late = [sum(x > deadline_ms for x in l) / len(l) for l in lat]
    passed = [p <= deadline_ms and lt <= 0.05 for p, lt in zip(p95, late)]
    return {
        "gpus": cfg.gpus, "tenants": tenants,
        "worst_p95_ms": round(max(p95), 3), "worst_late_pct": round(max(late), 4),
        "pass_tenants": sum(passed), "all_pass": all(passed),
        "fairness": round(max(p95) / max(min(p95), 1e-9), 3),
        "replication_ms": round(replication_ms, 1),
    }
