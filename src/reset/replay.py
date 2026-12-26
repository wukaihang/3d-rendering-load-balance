"""Open-loop CUDA replay. Only a completed upload creates a readable slot."""

import concurrent.futures
import csv
import ctypes as ct
import gzip
import random
import sys
import time
from collections import Counter, deque
from pathlib import Path
from statistics import median

import numpy as np
from policy import CAP, METHODS, B, G, layout, score, trace

work, out = map(Path, sys.argv[1:3])
full = sys.argv[3] in ("full", "lower")
prefix = sys.argv[3]
lib = ct.CDLL(str((work / "service.so").resolve()))
lib.host.restype = ct.c_void_p
lib.upload.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
clock = lambda: time.perf_counter_ns() / 1e6
blocks = {}
streams = []


def writer(name, header):
    path = out / f"{prefix}_{name}.csv"
    stream = path.open("w")
    streams.append(stream)
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(header.split())
    return w.writerow


ledger = writer("blocks", "block model source first cells bytes")
timing = writer(
    "calibration", "kind gpu destination block bytes repetition ms peer_access"
)
runkey = "mix n seed method "
requests = writer(
    "requests", runkey + "due tenant frame block state dispatch gpu slot start end"
)
copies = writer("copies", runkey + "kind gpu slot old block bytes start ready")
plans = writer(
    "plans",
    runkey
    + "frame block gpu readers duration probability saved external bandwidth opportunity net chosen",
)
runs = writer("runs", runkey + "preload_ms count bytes finish_ms")
lib.init(CAP + 1, 259200000)


def storage(n):
    ptr = lib.host(ct.c_size_t(n * 20))
    return np.ctypeslib.as_array((ct.c_float * (n * 5)).from_address(ptr)).reshape(
        -1, 5
    )


def register(model, name, data, parts):
    first = 0
    for b, n in parts:
        assert b not in blocks and n <= 12960000 and first + n <= len(data)
        blocks[b] = (data[first : first + n], int(model != "REGIS"))
        ledger([b, model, name, first, n, n * 20])
        first += n
    if full:
        assert first == len(data)


def terrain(p):
    z = np.frombuffer(gzip.decompress(p.read_bytes()), ">i2").reshape(3601, 3601)[::-1]
    assert (z != -32768).all(), p
    data = storage(3600**2)
    a = data.reshape(3600, 3600, 5)
    a.view("<u4")[:, :, 0] = np.arange(3600**2, dtype=np.uint32).reshape(3600, 3600)
    for i, (y, x) in enumerate([(0, 0), (0, 1), (1, 1), (1, 0)], 1):
        a[:, :, i] = z[y : y + 3600, x : x + 3600]
    return data


raw = np.memmap(work / "cells.bin", dtype="<f4", mode="r").reshape(-1, 5)
data = storage(len(raw))
data[:] = raw
parts = [(i, 2000000 + i * 300000) for i in range(4)]
remaining = len(raw) - sum(n for _, n in parts)
while full and remaining:
    size = min(12960000, remaining)
    parts.append((16 + len(parts) - 4, size))
    remaining -= size
register("REGIS", "REGIS.nc", data, parts)
extra = []
for i, model in enumerate(["Rockies", "Plains", "Midwest"], 1):
    paths = sorted(Path("data", model).glob("*.hgt.gz"))
    register(model, paths[0].name, terrain(paths[0]), [(4 * i + j, 3240000) for j in G])
    extra.extend(paths[1:])
if full:
    assert len(extra) == 417
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for path, a in zip(extra, pool.map(terrain, extra)):
            register(path.parent.name, path.name, a, [(len(blocks), len(a))])
    assert sum(a.nbytes for a, _ in blocks.values()) > 4 * 24564 * 2**20
size = {b: a.nbytes for b, (a, _) in blocks.items()}


def load(g, j, b):
    lib.upload(g, j, blocks[b][0].ctypes.data, size[b])


def wait(g, k):
    while not lib.done(g, k):
        pass


service = {}
band = {}
for g in G:
    for b in list(B) + [22] if full else B:
        samples = []
        times = []
        for r in range(4):
            start = clock()
            load(g, 0, b)
            wait(g, 1)
            samples.append(clock() - start)
            timing(["host", g, g, b, size[b], r, samples[-1], 0])
            start = clock()
            lib.serve(g, 0, size[b], blocks[b][1], r * 7)
            wait(g, 0)
            times.append(clock() - start)
            timing(["render", g, g, b, size[b], r, times[-1], 0])
        service[g, b] = median(times[1:])
        band[g, b] = median(samples[1:])
    for dest in G:
        if dest != g:
            for r in range(4):
                start = clock()
                can = lib.peer(g, dest, size[15])
                timing(["peer", g, dest, 15, size[15], r, clock() - start, can])
print("calibrated", median(service.values()), median(band.values()), flush=True)


def sweep(n, seed):
    # One exhaustive pass with interleaved shared interactions. No duplication
    # contributes to the unique-byte count. Tenants follow regional routes.
    seq = [[] for _ in range(n)]
    # Assign contiguous regional transects, then permute their tenant IDs.
    routes = list(range(n))
    random.Random(seed).shuffle(routes)
    order = sorted(blocks, key=lambda b: (blocks[b][1], b))
    for i, b in enumerate(order):
        seq[routes[i * n // len(order)]].append(b)
    rows = trace(
        "surprise" if seed == 53 else "shared", n, seed, 2 * max(map(len, seq))
    )
    return [
        (due, t, f, seq[t][f // 2] if f % 2 == 0 and f // 2 < len(seq[t]) else b, state)
        for due, t, f, b, state in rows
    ]


def run(mix, n, seed, method, rows, pilot):
    key = [mix, n, seed, method]
    cards = layout(method, pilot, seed)
    home = {
        b: b % 4 if b in cards[b % 4] else next(g for g in G if b in cards[g])
        for b in B
    }
    # All methods reserve the same ninth slot for demand paging.
    slots = [[None] * (CAP + 1) for _ in G]
    readers = Counter()
    touched = Counter()
    q = [deque() for _ in G]
    active = [None] * 4
    writing = [None] * 4
    busy = [0.0] * 4
    history = deque(maxlen=n * 8)
    observed = dict(service)
    events = []
    transfers = []
    decisions = []
    now = clock()
    for j in range(CAP):
        for g in G:
            if j < len(cards[g]):
                b = cards[g][j]
                load(g, j, b)
                slots[g][j] = b
        for g in G:
            wait(g, 1)
    preload = clock() - now
    origin = clock()
    for g in G:
        for j, b in enumerate(cards[g]):
            transfers.append(["preload", g, j, -1, b, size[b], -preload, 0])

    def copy(g, j, b, kind):
        old = slots[g][j]
        assert writing[g] is None and not readers[g, j] and home.get(old) != g
        slots[g][j] = None
        writing[g] = [
            kind,
            g,
            j,
            old if old is not None else -1,
            b,
            size[b],
            clock() - origin,
        ]
        load(g, j, b)

    def hosts(b):
        return [g for g in G if b in slots[g]]

    def propose(f, now):
        if method not in ("wait", "window", "burst", "readers", "rescue"):
            return
        heat = Counter(r[3] for r in history)
        for b, count in heat.most_common():
            if b not in B or any(w and w[4] == b for w in writing):
                continue
            hits = [r for r in history if r[3] == b]
            last = [r for r in hits if r[2] == f - 1]
            concurrent = len({r[1] for r in last})
            duration = 0
            frames = Counter(r[2] for r in hits)
            while frames[f - 1 - duration]:
                duration += 1
            prob = (1 + sum(min(k, concurrent) for k in frames.values())) / (1 + count)
            if full and method == "rescue":
                # Persistence of recent readers on the next visit to this
                # interaction stream. Even frames are regional paging jobs.
                prior = [r for r in history if r[2] % 2 and r[2] < f - 2]
                past = {(r[1], r[2]): r[3] for r in history}
                transitions = [
                    past.get((r[1], r[2] + 2)) == b for r in prior if r[3] == b
                ]
                prob = (1 + sum(transitions)) / (2 + len(transitions))
            if method in ("wait", "window") and count < 2 * 8 * n / 16:
                continue
            if method == "burst" and concurrent < n / 2:
                continue
            if method in ("readers", "rescue") and concurrent < 2:
                continue
            options = []
            for g in G:
                if writing[g] or b in slots[g]:
                    continue
                free = [
                    j
                    for j, z in enumerate(slots[g][:CAP])
                    if home.get(z) != g and not readers[g, j]
                ]
                if not free:
                    continue
                j = min(free, key=lambda j: (slots[g][j] != None, touched[g, j]))
                victim = slots[g][j]
                delay = max(0, busy[g] - now)
                queue = [(max(0, busy[h] - now), observed[h, b]) for h in hosts(b)]
                penalty = heat[victim] / max(1, n * 8) + size[b] / 259200000
                values = score(
                    concurrent,
                    duration,
                    prob,
                    queue,
                    observed[g, b],
                    band[g, b],
                    delay,
                    penalty,
                )
                options.append(
                    (values[-1] if method == "rescue" else -busy[g], g, j, values)
                )
            if not options:
                continue
            best = max(options)
            for option in options:
                net, g, j, values = option
                chosen = option == best and (method != "rescue" or net > 0)
                decisions.append(
                    [f, b, g, concurrent, duration, prob, *values, int(chosen)]
                )
                if chosen:
                    copy(g, j, b, "replica")

    pending = deque()
    index = 0
    last_frame = -1
    while len(events) < len(rows) or any(writing):
        for g in G:
            if writing[g] and lib.done(g, 1):
                record = writing[g]
                slots[g][record[2]] = record[4]
                transfers.append(record + [clock() - origin])
                writing[g] = None
            if active[g] and lib.done(g, 0):
                r = active[g]
                end = clock() - origin
                events.append(r + [end])
                readers[g, r[7]] -= 1
                observed[g, r[3]] = 0.75 * observed.get(
                    (g, r[3]), end - r[-1]
                ) + 0.25 * (end - r[-1])
                active[g] = None
            if q[g] and not active[g]:
                r = q[g].popleft()
                b, j = r[3], r[7]
                assert slots[g][j] == b and readers[g, j] > 0
                active[g] = r + [clock() - origin]
                lib.serve(g, j, size[b], blocks[b][1], r[4])
        now = clock() - origin
        while index < len(rows) and rows[index][0] <= now:
            row = rows[index]
            f = row[2]
            if f > last_frame:
                propose(f, now)
                last_frame = f
            history.append(row)
            pending.append(row)
            index += 1
        for _ in range(len(pending)):
            r = pending.popleft()
            b = r[3]
            hs = hosts(b)
            if not hs:
                assert b not in B
                g = b % 4
                if not writing[g] and not readers[g, CAP]:
                    copy(g, CAP, b, "demand")
                pending.append(r)
                continue
            g = min(hs, key=lambda g: busy[g])
            j = slots[g].index(b)
            readers[g, j] += 1
            touched[g, j] = now
            dispatch = clock() - origin
            q[g].append([*r, dispatch, g, j])
            busy[g] = max(busy[g], dispatch) + observed.get((g, b), 4.0)
    assert not any(readers.values()) and not pending
    for r in events:
        requests(key + r)
    for r in transfers:
        copies(key + r)
    for r in decisions:
        plans(key + r)
    runs(
        key
        + [
            preload,
            sum(map(len, cards)),
            sum(size[b] for c in cards for b in c),
            events[-1][-1],
        ]
    )
    for stream in streams:
        stream.flush()
    print(*key, round(events[-1][-1]), flush=True)


def equal_hits(mix, n, seed):
    # Exactly 24 hits to block 0 in either case. Other queries preserve time
    # and state, and avoid accidental hits on the target.
    rows = []
    for due, t, f, b, state in trace("private", n, seed):
        target = t == 0 if mix == "solo" else t < 8 and 8 <= f < 11
        rows.append((due, t, f, 0 if target else 1 + b % 15, state))
    assert sum(r[3] == 0 for r in rows) == 24
    return rows


mixes = (
    ["sweep"]
    if full
    else ["solo", "crowd"]
    if prefix == "matched"
    else ["private", "shared", "surprise"]
)
grid = {
    "hot": [4, 8, 12, 16, 24],
    "edge": [20, 32],
    "matched": [24],
    "full": [4, 8, 12],
    "lower": [3],
}
for mix in mixes:
    for n in grid[prefix]:
        for seed in [51, 52, 53] if full else [41, 42, 43]:
            rows = (
                sweep(n, seed)
                if full
                else equal_hits(mix, n, seed)
                if prefix == "matched"
                else trace(mix, n, seed)
            )
            pilot = trace(
                "shared" if full else "private" if prefix == "matched" else mix,
                n,
                seed + 10000,
                8,
            )
            methods = METHODS.copy()
            random.Random(seed + n).shuffle(methods)
            for method in methods:
                run(mix, n, seed, method, rows, pilot)
for stream in streams:
    stream.close()
