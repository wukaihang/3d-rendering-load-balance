"""Small exact CPU oracles for the four revised proposals. Python 3.9+, no renderer."""
import heapq
from itertools import combinations
from collections import Counter
import random

rng = random.Random(20261222)
neg, inf = float('-inf'), float('inf')


def masks(n):
    return [()] + [(i,) for i in range(n)] + list(combinations(range(n), 2))


def score(q, h):
    c, a, p = q
    return c + sum(a[i] for i in h) + p.get(h, 0)


def sparse(q, excluded=frozenset()):
    """Max signed expression with up to two hidden groups and excluded masks."""
    c, a, p = q
    order = sorted(range(len(a)), key=a.__getitem__, reverse=True)
    best = neg if () in excluded else c
    for h in p:
        if h not in excluded:
            best = max(best, score(q, h))
    for i in order:
        if (i,) not in excluded:
            best = max(best, c + a[i])
        for j in order:
            h = (min(i, j), max(i, j))
            if i != j and h not in p and h not in excluded:
                best = max(best, c + a[i] + a[j])
                break
    return best


def coefficients(n, jobs, d, g, limited=False):
    """Integer proxy 4 L_g - sum L. Jobs are (arrival, owner, group, tile, weight)."""
    c, a, p, tile = 0, [0] * n, Counter(), {}
    for t, u, i, b, w in sorted(jobs):
        if t > d:
            break
        sign = 4 * (u == g) - 1
        c += sign * w
        a[i] -= sign * w
        members = tile.setdefault((u, b), set())
        if not limited or len(members) < 3:
            members.add(i)
    for (u, b), s in tile.items():
        w = (4 * (u == g) - 1) * (2 + b % 3)
        c += w
        if len(s) == 1:
            a[next(iter(s))] -= w
        if len(s) == 2:
            p[tuple(sorted(s))] -= w
    return c, tuple(a), {h: v for h, v in p.items() if v}


def raw(jobs, d, h):
    load, touched = [0] * 4, set()
    for t, u, i, b, w in jobs:
        if t <= d and i not in h:
            load[u] += w
            touched.add((u, b))
    for u, b in touched:
        load[u] += 2 + b % 3
    return [4 * v - sum(load) for v in load]


class MaxMap:
    """Bounded lazy heap, rebuilt occasionally. Amortized, not a worst-case heap."""
    def __init__(self):
        self.data = {}
        self.heap = []

    def put(self, k, v):
        self.data[k] = v
        heapq.heappush(self.heap, (-v, k))
        if len(self.heap) > 3 * len(self.data) + 2:
            self.heap = [(-v, k) for k, v in self.data.items()]
            heapq.heapify(self.heap)

    def peak(self):
        while self.heap and self.data[self.heap[0][1]] != -self.heap[0][0]:
            heapq.heappop(self.heap)
        return -self.heap[0][0] if self.heap else neg


class Sweep:
    """Edges oriented by degeneracy. Complement pairs represented by disjoint ranges."""
    def __init__(self, n, edges):
        adj = [set() for _ in range(n)]
        for i, j in edges:
            adj[i].add(j)
            adj[j].add(i)
        # Linear scan for the minimum degree is fine for these tiny test instances.
        order, rest = [], set(range(n))
        self.out = [[] for _ in range(n)]
        while rest:
            i = min(rest, key=lambda x: (len(adj[x]), x))
            order.append(i)
            rest.remove(i)
            self.out[i] = sorted(adj[i])
            for j in self.out[i]:
                adj[j].remove(i)
        self.pos = {i: k for k, i in enumerate(order)}
        self.N = 1 << (n - 1).bit_length()
        self.a, self.p = [0] * n, {h: 0 for h in edges}
        self.inc = [MaxMap() for _ in range(n)]
        self.left = [MaxMap() for _ in range(2 * self.N)]
        self.right = [neg] * (2 * self.N)
        self.reg = [[] for _ in range(n)]
        self.best = MaxMap()
        self.best.put(-1, 0)
        for i in range(n):
            start = self.pos[i] + 1
            for stop in sorted(self.pos[j] for j in self.out[i]) + [n]:
                l, r = start + self.N, stop + self.N
                while l < r:
                    if l % 2:
                        self.reg[i].append(l)
                        l += 1
                    if r % 2:
                        r -= 1
                        self.reg[i].append(r)
                    l //= 2
                    r //= 2
                start = stop + 1
        for i in range(n):
            self.vertex(i, 0)

    def pair_at(self, j):
        self.best.put(2 * self.N + j, self.a[j] + max(0, self.inc[j].peak()))

    def node(self, v):
        self.best.put(v, self.left[v].peak() + self.right[v])

    def vertex(self, i, w):
        self.a[i] = w
        self.pair_at(i)
        for j in self.out[i]:
            self.inc[j].put(i, w + self.p[tuple(sorted((i, j)))])
            self.pair_at(j)
        for v in self.reg[i]:
            self.left[v].put(i, w)
            self.node(v)
        v = self.pos[i] + self.N
        self.right[v] = w
        while v:
            if v < self.N:
                self.right[v] = max(self.right[2*v], self.right[2*v+1])
            self.node(v)
            v //= 2

    def edge(self, h, w):
        self.p[h] = w
        i, j = sorted(h, key=self.pos.__getitem__)
        self.inc[j].put(i, self.a[i] + w)
        self.pair_at(j)

    def query(self, q):
        # This test driver compares arrays to extract changes. A renderer would feed events.
        c, a, p = q
        for i, v in enumerate(a):
            if self.a[i] != v:
                self.vertex(i, v)
        assert set(p) <= self.p.keys()
        for h in self.p:
            if self.p[h] != p.get(h, 0):
                self.edge(h, p.get(h, 0))
        return c + self.best.peak()


def diff(x, y):
    p, q = x[2], y[2]
    return (x[0] - y[0], tuple(i-j for i, j in zip(x[1], y[1])),
            {h: p.get(h, 0) - q.get(h, 0) for h in p.keys() | q.keys()
             if p.get(h, 0) != q.get(h, 0)})


def trial(old, new, hs, stats, r=3):
    """Oracle builds summaries by brute force, then tests top-r upper bounds and fallback."""
    delta = [diff(x, y) for x, y in zip(new, old)]

    def solve(l, u):
        if u-l == 1:
            stats['leaves'] += 1
            return sparse(new[l])
        if all(delta[t] == delta[l] for t in range(l+1, u)):
            z = delta[l]
            rows = sorted(((max(score(q, h) for q in old[l:u]), h) for h in hs), reverse=True)
            fixed = max(v + score(z, h) for v, h in rows[:r])
            rest = rows[r][0] + sparse(z, {h for v, h in rows[:r]}) if r < len(rows) else neg
            upper = max(fixed, rest)
            loose = rows[0][0] + sparse(z)
            actual = max(score(q, h) for q in new[l:u] for h in hs)
            assert fixed <= actual <= upper <= loose
            stats['bounds'] += 1
            stats['strict'] += upper < loose
            if fixed >= rest:
                stats['solved'] += 1
                return fixed
        m = (l+u)//2
        return max(solve(l, m), solve(m, u))
    return solve(0, len(old))


def test_load():
    stats = Counter()
    for _ in range(60):
        n = rng.randint(1, 10)
        hs = masks(n)
        jobs = [(rng.randrange(10), rng.randrange(4), rng.randrange(n), rng.randrange(5),
                 rng.randint(1, 6)) for k in range(65)]
        moved = list(jobs)
        k = rng.randrange(len(jobs))
        t, u, i, b, w = moved[k]
        moved[k] = t, (u+1) % 4, i, b, w
        ds = list(range(-1, 12))
        check = [{h: raw(jobs, d, h) for h in hs} for d in ds]
        changed = max(max(raw(moved, d, h)) for h in hs for d in ds)
        scores = []
        for g in range(4):
            old = [coefficients(n, jobs, d, g) for d in ds]
            new = [coefficients(n, moved, d, g) for d in ds]
            edges = set().union(*(q[2] for q in old))
            sweep = Sweep(n, edges)
            for idx, (d, q) in enumerate(zip(ds, old)):
                assert q == coefficients(n, jobs, d, g, limited=True)
                for h in hs:
                    assert score(q, h) == check[idx][h][g]
                    stats['mask_checks'] += 1
                assert sweep.query(q) == sparse(q) == max(row[g] for row in check[idx].values())
                stats['sweeps'] += 1
            answer = trial(old, new, hs, stats)
            assert answer == max(score(q, h) for q in new for h in hs)
            scores.append(answer)
            stats['trials'] += 1
        assert max(scores) == changed
    for n in (1, 2, 5, 15, 30):
        hs = masks(n)
        for density in (0, 0.1, 0.5, 1):
            edges = {h for h in hs if len(h) == 2 and rng.random() < density}
            sweep = Sweep(n, edges)
            for _ in range(25):
                q = (rng.randint(-5, 5), [rng.randint(-9, 9) for i in range(n)],
                     {h: rng.randint(-7, 7) for h in edges if rng.random() < 0.7})
                assert sweep.query(q) == sparse(q) == max(score(q, h) for h in hs)
                stats['synthetic'] += 1
    print('3.1 & 3.2', dict(stats))


def test_history():
    # Fragment f has fixed group, task, clip coordinate and total key.
    # An assignment is known at task granularity. No current depth used for certification.
    stats = Counter()
    for _ in range(80):
        tasks = list(range(14))
        layer = [rng.randrange(6) for i in tasks]
        pixels = [list(range(i*18, i*18+18)) for i in range(8)]
        fs = sum(pixels, [])
        job = {f: rng.choice(tasks) for f in fs}
        q = {f: rng.randrange(13) for f in fs}
        key = {f: (rng.randrange(7), f) for f in fs}
        empty = (inf, -1)

        def eligible(f, subset, clip):
            return job[f] in subset and q[f] <= clip

        def local(p, subset, clip):
            return min((key[f] for f in p if eligible(f, subset, clip)), default=empty)

        hist = []
        for step in range(25):
            enabled = set(rng.sample(range(6), rng.randint(0, 6)))
            clip = rng.randrange(-1, 13)
            owner = {i: rng.randrange(4) for i in tasks if layer[i] in enabled}
            cur = set(owner)
            groups = [{i for i in cur if owner[i] == g} for g in range(4)]
            master = [local(p, groups[0], clip) for p in pixels]
            records = hist + [(groups[0], clip, master)]
            incumbents, need = [], set()
            for px, p in enumerate(pixels):
                B = min((z[px] for subset, d, z in records if z[px] != empty
                         and eligible(z[px][1], cur, clip)), default=empty)
                incumbents.append(B)
                # Equivalent to OR of histories with z >= B, no fragment enumeration.
                covered = set().union(*(s for s, d, z in records if d >= clip and z[px] >= B))
                for g in range(1, 4):
                    if groups[g] - covered:
                        need.add(g)
            # One tile = 8 pixels. Every response covers the full current task subset.
            for g in {1, 2, 3} - need:
                stats['skipped_nonempty_draw_lists'] += bool(groups[g])
            answers = [(groups[g], clip, [local(p, groups[g], clip) for p in pixels])
                       for g in sorted(need)]
            for px, p in enumerate(pixels):
                result = min([incumbents[px]] + [z[px] for s, d, z in answers])
                assert result == local(p, cur, clip)
                stats['pixels'] += 1
            hist = (records + answers)[-8:]
            stats['frames'] += 1
    print('4.1', dict(stats))


def test_mixed():
    stats = Counter()
    for _ in range(160):
        n = rng.randint(2, 10)
        pxs = [set(rng.sample(range(n), rng.randrange(min(n, 5)+1))) for __ in range(7)]
        nbrs = [set() for i in range(n)]
        for s in pxs:
            for i in s:
                nbrs[i].update(s-{i})
        touched = {i for i in range(n) if nbrs[i]}
        duos = {(i, j) for i in touched for j in nbrs[i] if
                i < j and nbrs[i] == {j} and nbrs[j] == {i}}
        for h in masks(n):
            hide = set(h)
            mixed = any(s & hide and s - hide for s in pxs)
            assert mixed == (bool(touched & hide) and h not in duos)
            merged = set().union(*pxs)
            assert not mixed or (merged & hide and merged - hide)
            stats['tile_masks'] += 1
    # Fresh anchors and exact support. Enumerate arbitrary distinct key orders by random samples.
    for _ in range(1000):
        owner = [rng.randrange(4) for i in range(20)]
        layer = [rng.randrange(6) for i in owner]
        hide = set(rng.choice(masks(6)))
        pixels = [rng.sample(range(20), rng.randrange(21)) for i in range(6)]
        reference = lambda p: next((k for k, i in enumerate(p) if layer[i] not in hide), inf)
        request, coarse, B = set(), set(), []
        for p in pixels:
            old = [[k for k, i in enumerate(p) if owner[i] == g] for g in range(4)]
            live = [[k for k in ks if layer[p[k]] not in hide] for ks in old]
            best = min([ks[0] for ks, keep in zip(old, live) if ks and ks[0] in keep]
                       + live[0] + [inf])
            B.append(best)
            for g in range(1, 4):
                if live[g] and len(old[g]) > len(live[g]):
                    coarse.add(g)
                if live[g] and old[g][0] not in live[g] and old[g][0] < best:
                    request.add(g)
        assert request <= coarse
        for p, best in zip(pixels, B):
            assert min([best]+[k for k, i in enumerate(p)
                if owner[i] in request and layer[i] not in hide]) == reference(p)
            stats['anchor_pixels'] += 1
    # Unique multilinear representation via Boolean lattice difference transform.
    for m in range(1, 7):
        a = [int(any((z >> (2*i)) & 3 == 0 for i in range(m))) for z in range(4**m)]
        for i in range(2*m):
            for z in range(4**m):
                if z & (1 << i):
                    a[z] -= a[z ^ (1 << i)]
        assert sum(v != 0 for v in a[1:]) == 3**m
        stats['coefficient_cases'] += 1
    print('4.2', dict(stats))


def test_counterexamples():
    # 3.1 Identical singleton statistics, unequal after hiding two layers.
    maps = [({'A', 'B'}, {'C', 'D'}), ({'A', 'C'}, {'B', 'D'})]
    def counts(h):
        return [sum(bool(s-h) for s in tiles) for tiles in maps]
    assert all(counts(set(s)) == [2, 2] for s in ['', 'A', 'B', 'C', 'D'])
    assert counts(set('AB')) == [1, 2]
    # 3.2 A witness-only update and the sum of independent maxima both miss the new peak.
    old, delta = [10, 9], [-2, 3]
    assert (old[0]+delta[0], max(old)+max(delta), max(a+b for a,b in zip(old, delta))) == (8,13,12)
    # 4.1 The former global winner X disappeared, both retained records are required.
    histories = [(set('AB'), 2, 'A'), (set('BC'), 4, 'B'), (set('XA'), 1, 'X')]
    current = set('ABC')
    B = min(k for support, k, f in histories if f in current)
    valid = [s for s,k,f in histories if k >= B]
    assert not any(current <= s for s in valid) and current <= set.union(*valid)
    # Without the BC record, these worlds give identical local XA and AB minima.
    worlds = [dict(A=2,B=4,C=c,X=1) for c in (1.5, 8)]
    assert all([min(w[k] for k in s) for s in ['XA','AB']] == [1,2] for w in worlds)
    assert [min(w[k] for k in current) for w in worlds] == [1.5, 2]
    # 4.2 Each card gets two tasks, both cards nonempty now. Count mixed locations.
    def future(blocks):
        return sum(set(b) == {'A','R'} for b in blocks)
    assert [future(b) for b in [['AA','RR'],['AR','AR']]] == [0,2]
    # Both layers present in each tile. Only the second tile has a mixed pixel.
    assert [any(set(s) == {'A','R'} for s in tile) for tile in [('A','R'), ('AR','')]] == [False, True]
    print('Counterexamples passed for all four proposals')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    test_counterexamples()
    test_load()
    test_history()
    test_mixed()
