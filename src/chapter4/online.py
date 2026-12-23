"""Chapter 4, 创新点 4-3: correlation-aware online sharding and dispatch.

An online decision layer over the FIFO service model.  It observes the request
stream one slot at a time (no future), maintains a per-GPU LRU block residency
under a fixed VRAM budget, detects *shared hotspots* (blocks co-accessed by
several tenants inside a sliding window) and, for those blocks only, replicates
them to an additional card to relieve contention; every request is then
dispatched to the least-loaded card that already hosts its block.  The objective
is the worst-tenant P95, i.e. the deliverable capacity, not the average wait.

The baselines (fixed equal/hot sharding, heat+affinity, phase co-location,
learning/rolling prediction, full-window replay) are *comparison* arms and are
deferred, per the current scope.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .capacity import Calibration


@dataclass
class OnlineConfig:
    gpus: int = 4
    budget: int = 14           # resident blocks per card (M00 four-card: 14)
    window: int = 32           # hotspot detection window (slots)
    threshold: int = 3         # co-access count that marks a block as shared
    max_replicas: int = 3      # max cards hosting one shared block
    max_total_replicas: int = 8  # global replication budget (spare slots)
    seed: int = 0


def simulate_online(trace: np.ndarray, cal: Calibration, cfg: OnlineConfig) -> list[tuple[int, int, float]]:
    """Run the online dispatcher over a (tenant, slot, 2) block/state trace.

    Returns ``(tenant, slot, latency_ms)`` with latency measured from the due
    time ``(slot + tenant/N) / hz`` (60 Hz).
    """
    tenants, slots, _ = trace.shape
    rng = np.random.default_rng(cfg.seed)
    busy = [0.0] * cfg.gpus
    residency = [{} for _ in range(cfg.gpus)]          # block -> last-use slot
    window: deque[int] = deque(maxlen=cfg.window)      # recent block accesses
    result = []

    # Initial sharding: block b -> card b % gpus, preloaded before measurement.
    for b in range(trace[:, :, 0].max() + 1):
        g = b % cfg.gpus
        if len(residency[g]) < cfg.budget:
            residency[g][int(b)] = 0

    def draw_time(state):
        mu = cal.draw_ms.get(state) or float(np.mean(list(cal.draw_ms.values())))
        return max(0.0, rng.normal(mu, max(1e-3, mu * cal.jitter)))

    def hosts(block):
        return [g for g in range(cfg.gpus) if block in residency[g]]

    def shared(block):
        return sum(1 for b in window if b == block) >= cfg.threshold

    replicas_done = 0
    replication_ms = 0.0
    for s in range(slots):
        for t in range(tenants):
            block, state = int(trace[t, s, 0]), int(trace[t, s, 1])
            window.append(block)

            hs = hosts(block)
            # Replicate a shared hotspot to the least-loaded card as a background
            # prefetch (does not block serving; only demand misses block).
            if (shared(block) and len(hs) < cfg.max_replicas
                    and replicas_done < cfg.max_total_replicas):
                candidates = [g for g in range(cfg.gpus)
                              if block not in residency[g] and len(residency[g]) < cfg.budget]
                if candidates:
                    g = min(candidates, key=lambda x: busy[x])
                    residency[g][block] = s
                    replication_ms += cal.load_ms
                    replicas_done += 1
                    hs = hosts(block)

            if hs:
                g = min(hs, key=lambda x: busy[x])
            else:
                g = min(range(cfg.gpus), key=lambda x: busy[x])
                if len(residency[g]) >= cfg.budget:
                    residency[g].pop(next(iter(residency[g])))
                residency[g][block] = s
                busy[g] += cal.load_ms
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
