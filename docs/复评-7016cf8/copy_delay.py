"""Sensitivity of the online policy to a finite time before replicas become usable.

A diagnostic, not a simulator of the physical PCIe fabric. The legacy branch
replays the original eviction test and miss timing for comparison. In the two
other arms the home blocks are pinned.
Pending transfers occupy memory and cannot be evicted until complete. Copies
can overlap each other without limit and do not slow rendering. As in the
original model, this ignores queued readers when retiring an old replica.
"""
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

from audit import ROOT, capacity, online, workpoint, baselines, write_csv


def delayed(tr, cal, delay, legacy=False):
    tenants, slots, _ = tr.shape
    cfg = online.OnlineConfig()
    nblocks = int(tr[:, :, 0].max()) + 1
    assert cfg.gpus == 4 and nblocks == 28 and cfg.max_replicas == 4
    busy = [0.] * 4
    cards = [{b: 0. for b in range(g, nblocks, 4)} for g in range(4)]
    recent = deque(maxlen=cfg.window * tenants)
    rng = np.random.default_rng(cfg.seed)
    lat = np.zeros((tenants, slots))
    copies = home_evictions = misses = 0

    def evict(g, now):
        nonlocal home_evictions
        card = cards[g]
        for k in card:
            if (k if legacy else g) != k % 4 and card[k] <= now:
                home_evictions += int(k % 4 == g)
                del card[k]
                return True
        return False

    for s in range(slots):
        now = s * 1000. / 60.
        for b, count in Counter(recent).items():
            if count < cfg.hot_factor * (recent.maxlen / nblocks):
                continue
            candidates = [i for i in range(4) if b not in cards[i]]
            if not candidates:
                continue
            g = min(candidates, key=busy.__getitem__)
            card = cards[g]
            if len(card) >= cfg.budget and not evict(g, now):
                continue
            card[b] = now + delay
            copies += 1
        for t in range(tenants):
            b, state = map(int, tr[t, s])
            recent.append(b)
            due = (s + t / tenants) * 1000. / 60.
            hosts = [g for g in range(4) if cards[g].get(b, np.inf) <= due]
            if not hosts:
                assert legacy and not delay
                misses += 1
                g = min(range(4), key=busy.__getitem__)
                if len(cards[g]) >= cfg.budget:
                    assert evict(g, due)
                busy[g] += cal.load_ms
                cards[g][b] = due
            else:
                g = min(hosts, key=busy.__getitem__)
            cards[g][b] = cards[g].pop(b)
            mu = cal.draw_ms[state]
            draw = max(0., rng.normal(mu, max(1e-3, mu * cal.jitter)))
            busy[g] = max(due, busy[g]) + draw
            lat[t, s] = busy[g] - due
    p95 = np.percentile(lat, 95, axis=1)
    passed = (p95 <= capacity.DEADLINE_MS) & ((lat > capacity.DEADLINE_MS).mean(axis=1) <= .05)
    return round(max(p95), 3), int(passed.sum()), copies, home_evictions, misses


def run(out):
    cal = capacity.calibrate(capacity.load_rows(ROOT / 'data/m00'))
    results = []
    for seed in range(20):
        base = workpoint.trace(seed=seed)
        samples = {'xor': base, 'natural': workpoint.trace(xor=False, seed=seed)}
        for s in ['hotspot_move', 'sync_recovery', 'phase_switch', 'tenant_leave']:
            samples[s] = baselines._scenario(base, s)
        if seed == 0:
            samples.update({f'hot{k}': workpoint.shared_hotspot(hot_tenants=k) for k in [4, 6, 8]})
        for name, tr in samples.items():
            immediate, p0, c0, evicted, misses = delayed(tr, cal, 0, legacy=True)
            ref = online.evaluate(tr, cal)
            assert (immediate, p0, round(c0 * cal.load_ms, 1)) == (
                ref['worst_p95_ms'], ref['pass_tenants'], ref['replication_ms'])
            pinned, p_pin, c_pin, _, _ = delayed(tr, cal, 0)
            later, passed, copies, _, _ = delayed(tr, cal, cal.load_ms)
            results.append(dict(scenario=name, seed=seed, immediate_ms=immediate, immediate_pass=p0,
                                immediate_copies=c0, home_evicted=evicted, demand_miss=misses,
                                pinned_ms=pinned, pinned_pass=p_pin, pinned_copies=c_pin,
                                delayed_ms=later, delayed_pass=passed,
                                delayed_copies=copies))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out, 'delay.csv', results)
    for name in dict.fromkeys(r['scenario'] for r in results):
        print(name, *(np.median([r[k] for r in results if r['scenario'] == name])
                      for k in ['immediate_ms', 'home_evicted', 'demand_miss', 'pinned_ms',
                                'delayed_ms', 'delayed_pass']))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
