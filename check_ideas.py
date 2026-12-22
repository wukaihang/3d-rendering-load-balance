"""Reproducible, synthetic checks for the two proposed mechanisms.

Run with Python 3.10+ and no dependencies. This is a finite discrete model,
not a mesh rasterizer, a scheduler benchmark, or a V100S measurement.
"""
import itertools
import random


def check_imbalance(rng):
    """Compare B=max_g sum_l [W_gl-mean_g W_gl]+ with all visibility masks.

    All calculations use four times the stated deviation to avoid rounding.
    Each cluster has discrete start/end events for a translating plane.
    """
    gpus = range(4)
    n = 6
    states = 0
    for _ in range(32):
        events = {}
        clusters = []
        for i in range(48):
            g, layer = rng.randrange(4), i % n
            start = rng.randrange(10)
            end = start + rng.randrange(1, 6)
            mixed, full = rng.randrange(1, 20), rng.randrange(1, 20)
            clusters.append((g, layer, start, end, mixed, full))
            events.setdefault(start, []).append((g, layer, mixed))
            events.setdefault(end, []).append((g, layer, full - mixed))
        w = [[0] * n for g in gpus]
        for d in range(-1, 15):
            for g, layer, change in events.get(d, []):
                w[g][layer] += change
            direct = [[0] * n for g in gpus]
            for g, layer, a, b, mixed, full in clusters:
                direct[g][layer] += 0 if d < a else mixed if d < b else full
            assert w == direct
            total = [sum(col) for col in zip(*w)]
            value = max(sum(max(0, 4 * x - y) for x, y in zip(row, total)) for row in w)
            exhaustive = 0
            for mask in itertools.product((0, 1), repeat=n):
                load = [sum(x * v for x, v in zip(row, mask)) for row in w]
                exhaustive = max(exhaustive, 4 * max(load) - sum(load))
                states += 1
            assert value == exhaustive
    print(f"PASS 3.1 | 32 assignments x 16 positions x 64 masks = {states} states")


def check_compositing(rng):
    """One sample per pixel. Each item is a cluster of discrete fragments.

    Build conservative tile sets from whole cluster footprints. Recompute all
    local images. Compare a deferred replica of each GPU's tiles with an
    independent global rendering, including empty pixels and depth ties.
    """
    cards, tiles, pixels = range(4), range(12), range(48)
    empty = (1000, -1, -1)
    scene = []
    for c in range(32):
        center = rng.randrange(48)
        # (pixel, coordinate along clipping axis, depth, id, color)
        scene.append([((center + j) % 48, rng.randrange(16), rng.randrange(5),
                       10 * c + j, c) for j in range(1 + rng.randrange(7))])
    footprint = [{p // 4 for p, *_ in cluster} for cluster in scene]

    def active(c, layer_mask, cut):
        return [f for f in scene[c] if (1 << (c % 6)) & layer_mask and f[1] <= cut]

    cache = [[empty] * 48 for g in cards]
    stale = [set() for g in cards]
    final = [empty] * 48
    assignment = [i % 4 for i in range(len(scene))]
    visible, cut = 63, 10
    prev = [[] for _ in scene]
    deferred_hits = 0
    for t in range(301):
        old = assignment[:]
        if t and t % 3 == 0:
            visible ^= 1 << rng.randrange(6)
        if t and t % 3 == 1:
            cut = rng.randrange(16)
        for _ in range(rng.randrange(1, 5)):
            assignment[rng.randrange(len(scene))] = rng.randrange(4)
        current = [active(c, visible, cut) for c in range(len(scene))]
        actual = [[empty] * 48 for g in cards]
        edit = set(tiles) if not t else set()
        dirty = [set(tiles) if not t else set() for g in cards]
        for c, fs in enumerate(current):
            if prev[c] != fs:
                edit.update(footprint[c])
            if prev[c] != fs or old[c] != assignment[c]:
                dirty[old[c]].update(footprint[c])
                dirty[assignment[c]].update(footprint[c])
            for p, _, z, key, color in fs:
                row = actual[assignment[c]]
                row[p] = min(row[p], (z, key, color))
        for g in cards:
            deferred_hits += len((stale[g] - dirty[g]) & edit)
            invalid = stale[g] | dirty[g]
            for tile in invalid & edit:
                lo = 4 * tile
                cache[g][lo:lo + 4] = actual[g][lo:lo + 4]
            stale[g] = invalid - edit
            for p in pixels:
                assert p // 4 in stale[g] or cache[g][p] == actual[g][p]
        for tile in edit:
            for p in range(tile * 4, tile * 4 + 4):
                final[p] = min(row[p] for row in cache)
        reference = [empty] * 48
        for c, cluster in enumerate(scene):
            if visible & (1 << (c % 6)):
                for p, x, z, key, color in cluster:
                    if x <= cut:
                        reference[p] = min(reference[p], (z, key, color))
        assert final == reference
        prev = current
    assert deferred_hits > 0
    print(f"PASS 4.1 | initial + 300 steps, {deferred_hits} stale-only card-tile refreshes")


def counterexample():
    # Two cards, one pixel. A moves from card 0 to 1 without a scene edit.
    # Then A is hidden. Only card 1 currently changes; the stale card 0
    # must also refresh, otherwise the removed foreground reappears.
    front, back, empty = (1, 0), (2, 1), (1000, -1)
    cached = [front, back]
    after_move = [empty, front]
    assert min(cached) == min(after_move)
    after_hide = [empty, back]
    wrong = min(cached[0], after_hide[1])
    assert wrong == front and min(after_hide) == back
    print("PASS 4.1 | dropping stale flags produces a wrong foreground in the two-card example")


def decision_examples():
    # Two equal-cost geological groups. Rows are GPUs, columns are groups.
    # Both plans are balanced when all groups are visible.
    def worst_gap(plan):
        return max(max(loads) - sum(loads) / 4
                   for a, b in itertools.product((0, 1), repeat=2)
                   for loads in [[a * x + b * y for x, y in plan]])

    before = [(8, 0), (8, 0), (0, 8), (0, 8)]
    after = [(4, 4)] * 4
    assert list(map(sum, before)) == list(map(sum, after))
    assert worst_gap(before) == 4 and worst_gap(after) == 0
    print("PASS 3.2 | equal all-visible loads; worst gaps for the two plans are 4 and 0")

    # Equal-sized moves to a remote card. The source-side updates are
    # identical in both alternatives, so we compare destination tiles only.
    edit = {1, 2, 3, 4}
    old_dirty = {1, 2}
    a, b = {1, 2, 5}, {3, 4, 6}
    extra = [len((edit & (old_dirty | m)) - (edit & old_dirty)) for m in (a, b)]
    assert extra == [0, 2]
    assert (old_dirty | a) - edit == {5} and (old_dirty | b) - edit == {6}
    print("PASS 4.2 | same move size; extra destination tiles now: 0 vs 2; deferred: 1 each")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that checks remain enabled.")
    check_imbalance(random.Random(2026))
    check_compositing(random.Random(2027))
    counterexample()
    decision_examples()
