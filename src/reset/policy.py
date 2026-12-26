"""Placement and deadline estimates, independent of the CUDA runtime."""

import itertools
import math
import random
from collections import Counter

G = range(4)
B = range(16)
METHODS = [
    "equal",
    "heat",
    "affinity",
    "pair",
    "opposite",
    "frey",
    "jaros",
    "wait",
    "window",
    "burst",
    "readers",
    "rescue",
]
PERIOD = 1000 / 60
LIMIT = 33.33
CAP = 8


def trace(mix, n, seed, frames=24):
    """16 active blocks, 4 models. Independent jitter, camera and user phases."""
    rng = random.Random(seed)
    phase = [rng.random() for _ in range(n)]
    offset = [rng.randrange(240) for _ in range(n)]
    result = []
    hot = 0
    for f in range(frames):
        if mix == "surprise" and f % 6 == 0:
            hot = rng.choice([0, 5, 10, 15])
        for t in range(n):
            b = (t % 4) * 4 + (t // 4 + f // 12) % 4
            if mix == "shared" and t < n // 2:
                b = 0 if f < 12 else 5
            if mix == "surprise" and t < 3 * n // 4:
                b = hot
            due = (f + phase[t]) * PERIOD + rng.uniform(-0.12, 0.12)
            result.append((due, t, f, b, offset[t] + f))
    return sorted(result)


def layout(method, pilot, seed):
    cards = [[] for _ in G]
    freq = Counter(r[3] for r in pilot)
    pref = Counter((r[3], r[1] % 4) for r in pilot)
    order = sorted(B, key=lambda b: -freq[b])
    if method == "frey":
        rng = random.Random(seed)
        # Random balanced distribution with two copies and no duplicate on a card.
        rng.shuffle(order)
        devices = list(G)
        rng.shuffle(devices)
        for i, b in enumerate(order):
            for j in (i, i + 1):
                cards[devices[j % 4]].append(b)

        def quality(c):
            # distance between centers in a virtual atlas (model, strip)
            return sum(
                math.sqrt(math.dist(divmod(i, 4), divmod(j, 4)))
                for i, j in itertools.combinations(c, 2)
            )

        while True:
            changed = False
            for i, j in itertools.combinations(G, 2):
                a, c = cards[i], cards[j]
                q = quality(a) + quality(c)
                best = None
                for x, y in itertools.product(set(a) - set(c), set(c) - set(a)):
                    left = [b if b != x else y for b in a]
                    right = [b if b != y else x for b in c]
                    val = quality(left) + quality(right)
                    if val > q + 1e-8:
                        best = (left, right)
                        q = val
                if best:
                    cards[i], cards[j] = best
                    changed = True
            if not changed:
                break
    elif method in ("jaros", "heat", "affinity"):
        for i, b in enumerate(order):
            free = [g for g in G if len(cards[g]) < CAP]
            if method == "jaros" and i < (4 * CAP - len(B)) // 3 and freq[b]:
                for card in cards:
                    card.append(b)
            else:

                def cost(g, b=b):
                    if method == "jaros":
                        return -pref[b, g], len(cards[g])
                    load = sum(freq[z] for z in cards[g])
                    return load - (pref[b, g] if method == "affinity" else 0), len(
                        cards[g]
                    )

                cards[min(free, key=cost)].append(b)
    else:
        for b in B:
            cards[b % 4].append(b)
            if method not in ("equal", "wait"):
                cards[(b + (2 if method == "opposite" else 1)) % 4].append(b)
    assert all(len(set(c)) == len(c) <= CAP for c in cards)
    return cards


def score(readers, duration, prob, queue, service, transfer, other, opportunity):
    """Fluid forecast in deadline misses over the next short window.
    queue is a list of (remaining work, service time) on existing hosts.
    other is the target's next-free delay. No service before transfer.
    """
    horizon = min(8, duration)

    def misses(extra):
        hosts = list(queue)
        if extra:
            hosts.append((max(other, transfer), service))
        late = 0
        for f in range(horizon):
            for j in range(readers):
                due = (f + j / readers) * PERIOD
                g = min(
                    range(len(hosts)), key=lambda g: max(hosts[g][0], due) + hosts[g][1]
                )
                ready, ms = hosts[g]
                end = max(ready, due) + ms
                late += end - due > LIMIT
                hosts[g] = (end, ms)
        return late

    saved = prob * (misses(False) - misses(True)) if readers > 1 else 0
    external = other / LIMIT * min(1, readers * service / PERIOD)
    cost = transfer / LIMIT
    return saved, external, cost, opportunity, saved - external - cost - opportunity
