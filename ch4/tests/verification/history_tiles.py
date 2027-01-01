"""Audit two-history tile reuse against full visibility, without a GPU.

Run without arguments for the finite check. A frozen TNO DAP2 subset, when
provided, also runs the REGIS II case in 实验设计.md. No network access here.
"""
import argparse
from bisect import bisect_right
import collections
import hashlib
from heapq import nsmallest
import itertools
import math
from pathlib import Path
import random
import struct
from typing import NamedTuple


class Fragment(NamedTuple):
    key: int
    height: float
    layer: int  # one-hot bit


class Query(NamedTuple):
    limit: float
    visible: int


BACKGROUND = Fragment((1 << 64) - 1, -math.inf, 0)
MAX_HIDDEN = 3
SUBSET_SHA256 = "893142359dec09a58a20a84c3ced4b655b5384c2c8c65e16b327313e3fdb3ba3"


def winner(pixel, query):
    """Independent full scan. Keys include the stable primitive ID."""
    return min((f for f in pixel if f.layer & query.visible and f.height <= query.limit),
               default=BACKGROUND)


def select(a, b, q):
    if not q.visible:
        return "empty"
    left = a.visible & q.visible if a.limit >= q.limit else 0
    right = b.visible & q.visible if b.limit >= q.limit else 0
    if (left | right) != q.visible:
        return "scan"
    if left == right:
        return "max"
    if left == q.visible:
        return "a"
    if right == q.visible:
        return "b"
    return "min"


def summarize(tile):
    layers = 0
    highest = -math.inf
    for f in tile:
        layers |= f.layer
        highest = max(highest, f.height)
    return Query(highest, layers)


def accepts(summary, q):
    return summary.limit <= q.limit and (summary.visible & ~q.visible) == 0


def combinations_of_tiles(left, right):
    return {"a": left, "b": right, "min": tuple(map(min, left, right)),
            "max": tuple(map(max, left, right)), "empty": (BACKGROUND,) * len(left)}


def general_bound(histories, q):
    """Slow per-layer bound, without the four-case reduction."""
    layers = q.visible
    lower = BACKGROUND.key
    while layers:
        bit = layers & -layers
        bound = max((f.key for old, f in histories
                     if old.visible & bit and old.limit >= q.limit), default=-1)
        lower = min(lower, bound)
        layers ^= bit
    upper = winner([f for _, f in histories], q)
    return upper if lower == upper.key else None


def require(condition, where):
    if not condition:
        raise ValueError(f"visibility mismatch at {where}")


def representatives(pixel, first, second):
    """Keep the four smallest per-layer heights in each key gap."""
    a, b = sorted((first.key, second.key))
    gaps = ({}, {}, {})
    for f in pixel:
        if f.key == a or f.key == b:
            continue
        gap = gaps[(f.key > a) + (f.key > b)]
        previous = gap.get(f.layer)
        if previous is None or f.height < previous.height:
            gap[f.layer] = f
    for gap in gaps:
        if len(gap) <= MAX_HIDDEN + 1:
            yield from gap.values()
        else:
            yield from nsmallest(MAX_HIDDEN + 1, gap.values(), key=lambda f: (f.height, f.layer))


def uncovered_intervals(pixel, first, second):
    """Emit (required hidden layers, competitor layer, start, end)."""
    retained = sorted({first, second} - {BACKGROUND}, key=lambda f: f.height)
    for f in pixel:
        if f == first or f == second:
            continue
        required = 0
        start = f.height
        for prior in retained:
            if prior.key >= f.key:
                continue
            if start < prior.height:
                yield required, f.layer, start, prior.height
                start = prior.height
            required |= prior.layer
            if required & f.layer:
                break  # Hiding this predecessor also hides the competitor.
        else:
            yield required, f.layer, start, math.inf


def compile_tile(pixels, left, right, *, reduce=True):
    """Index thresholds where some eligible, unsaved fragment beats both maps."""
    events = collections.defaultdict(list)
    for pixel, a, b in zip(pixels, left, right, strict=True):
        candidates = representatives(pixel, a, b) if reduce else pixel
        for required, layer, lo, hi in uncovered_intervals(candidates, a, b):
            events[required].append((lo, layer, 1))
            if hi < math.inf:
                events[required].append((hi, layer, -1))
    index = {}
    for required, changes in events.items():
        active = collections.Counter()
        mask = 0
        limits, values = [], []
        for d, group in itertools.groupby(sorted(changes), key=lambda x: x[0]):
            for _, bit, delta in group:
                active[bit] += delta
                if active[bit]:
                    mask |= bit
                else:
                    mask &= ~bit
            # At least one layer must stay visible under the allowed hide budget.
            value = -1 if mask.bit_count() > MAX_HIDDEN - required.bit_count() else mask
            if value != (values[-1] if values else 0):
                limits.append(d)
                values.append(value)
        if limits:
            index[required] = (limits, values)
    return index


def layer_ids(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length()
        bits ^= bit


def packed_index(index):
    """Eight bytes per group and per change. Group count lives in the tile header."""
    directory = bytearray()
    records = bytearray()
    for required, (limits, values) in sorted(index.items()):
        guards = bytes(layer_ids(required)).ljust(2, b"\0")
        if len(guards) > 2 or len(limits) > 65535:
            raise OverflowError("Requery the tile or widen its directory")
        directory.extend(struct.pack("<2sHI", guards, len(limits), len(records) // 8))
        for d, value in zip(limits, values, strict=True):
            labels = b"\xff" if value == -1 else bytes(layer_ids(value))
            require(len(labels) <= MAX_HIDDEN, "compressed layer count")
            records.extend(struct.pack("<f4s", d, labels))
    return bytes(directory + records)


def unpack_index(payload, groups):
    index = {}
    for i in range(groups):
        guards, count, offset = struct.unpack_from("<2sHI", payload, i * 8)
        required = sum(1 << (j - 1) for j in guards if j)
        limits, values = [], []
        for j in range(groups + offset, groups + offset + count):
            d, labels = struct.unpack_from("<f4s", payload, j * 8)
            limits.append(d)
            values.append(-1 if labels[0] == 255 else sum(1 << (k - 1) for k in labels if k))
        index[required] = (limits, values)
    return index


def checked_index(pixels, left, right):
    raw = compile_tile(pixels, left, right)
    unpruned = compile_tile(pixels, left, right, reduce=False)
    require(raw == unpruned, "per-gap pruning")
    encoded = packed_index(raw)
    decoded = unpack_index(encoded, len(raw))
    require(raw == decoded, "directory round trip")
    return decoded


def resolve(index, hidden, d):
    if hidden.bit_count() > MAX_HIDDEN:
        return False
    subset = hidden if hidden.bit_count() <= 2 else (hidden - 1) & hidden
    while True:
        if subset in index:
            limits, values = index[subset]
            i = bisect_right(limits, d) - 1
            if i >= 0 and values[i] & ~hidden:
                return False
        if not subset:
            return True
        subset = (subset - 1) & hidden


def check_finite():
    # Fragments 0 and 1 tie in depth. Layer 1 can have two fragments.
    pool = (Fragment(1 << 32, -0.0, 1), Fragment((1 << 32) + 1, 0, 2),
            Fragment(2 << 32, -1, 1), Fragment(3 << 32, 1, 4))
    pixels = [tuple(f for i, f in enumerate(pool) if mask & (1 << i)) for mask in range(16)]
    queries = [Query(d, v) for d in (-2, -1, 0, 1) for v in range(8)]
    images = {q: tuple(winner(p, q) for p in pixels) for q in queries}
    checks = hits = combined = 0
    for a, b in itertools.combinations_with_replacement(queries, 2):
        choices = combinations_of_tiles(images[a], images[b])
        summaries = {k: summarize(tile) for k, tile in choices.items()}
        per_pixel = [compile_tile([p], [left], [right]) for p, left, right in zip(pixels, images[a], images[b])]
        index = checked_index(pixels, images[a], images[b])
        for q in queries:
            covers_tile = True
            mode = select(a, b, q)
            proposed = choices.get(mode)
            tile_pass = proposed is not None and accepts(summaries[mode], q)
            expected = True
            for i, actual in enumerate(images[q]):
                exact = general_bound(((a, images[a][i]), (b, images[b][i])), q)
                predicted = None
                if proposed is not None and accepts(summarize([proposed[i]]), q):
                    predicted = proposed[i]
                require(predicted == exact and (exact is None or exact == actual), (a, b, q, i))
                assembled = winner((images[a][i], images[b][i]), q)
                ok = resolve(per_pixel[i], 7 ^ q.visible, q.limit)
                require(ok == (assembled == actual), ("pixel index", a, b, q, i))
                covers_tile &= ok
                combined += ok
                expected &= exact is not None
                checks += 1
                hits += exact is not None
            require(tile_pass == expected, (a, b, q))
            require(covers_tile == resolve(index, 7 ^ q.visible, q.limit), ("index", a, b, q))
    print("Finite pixel checks, summary, indexed, errors:", checks, hits, combined, 0)


def check_breakpoints():
    """Exercise ties, duplicate layers and switches at or next to FP32 endpoints."""
    rng = random.Random(4361)
    bits = (1, 2, 4, 8, 16, 1 << 131)
    visible = sum(bits)
    masks = [sum(group) for n in range(4) for group in itertools.combinations(bits, n)]
    values = (-2.0, -1.0, 0.0, 1.0, 2.0)
    thresholds = [-3.0, *values, 3.0, 1 - 2**-24, 1 + 2**-23]
    checks = certified = 0
    for _ in range(100):
        pixels = []
        for _ in range(rng.randrange(1, 8)):
            pixels.append([Fragment((rng.randint(1, 3) << 32) | i, rng.choice(values), rng.choice(bits))
                           for i in range(rng.randrange(14))])
        a, b = [Query(rng.choice(values), visible ^ rng.choice(masks)) for _ in range(2)]
        left = [winner(p, a) for p in pixels]
        right = [winner(p, b) for p in pixels]
        index = checked_index(pixels, left, right)
        for hidden, d in itertools.product(masks, thresholds):
            q = Query(d, visible ^ hidden)
            exact = all(winner(p, q) == winner((x, y), q) for p, x, y in zip(pixels, left, right))
            require(exact == resolve(index, hidden, d), ("breakpoint", a, b, q))
            certified += exact
            checks += 1
        require(not resolve(index, visible, 0), "out-of-budget fallback")
    # The first three distinct layers can all be hidden. A three-record
    # synopsis would miss the fourth layer just as it becomes eligible.
    pool = [Fragment(i + 1, i, 1 << i) for i in range(5)]
    index = checked_index([pool], [BACKGROUND], [BACKGROUND])
    require(resolve(index, 7, 2) and not resolve(index, 7, 3), "fourth layer")
    print("Breakpoint tile checks, certified, errors:", checks, certified, 0)


def check_routing():
    # The original summaries of the two GPUs stay fixed when y and z swap.
    c, x, y, z = 1, 2, 4, 8
    histories = [Query(1, c | obj) for obj in (x, y, z)]
    target = Query(1, c)
    original = None
    for swapped in (False, True):
        pixels = [[Fragment(8 + i, 0, c)] for i in range(2)]
        for bit, position in [(x, 0), (y, 1 - int(swapped)), (z, int(swapped))]:
            pixels[position].append(Fragment(bit // 2, 1, bit))
        truth = tuple(winner(p, target) for p in pixels)
        images = [tuple(winner(p, q) for p in pixels) for q in histories]
        singles = list(map(summarize, images))
        require(original is None or original == singles, "single-history signals")
        original = singles
        possible = []
        for gpu in (0, 1):
            mode = select(histories[0], histories[gpu + 1], target)
            choices = combinations_of_tiles(images[0], images[gpu + 1])
            require(truth not in (choices["a"], choices["b"]), "single tile oracle")
            index = checked_index(pixels, choices["a"], choices["b"])
            certified = resolve(index, x | y | z, target.limit)
            require(certified == accepts(summarize(choices[mode]), target), "route index")
            if certified:
                require(choices[mode] == truth, "combined keys")
                possible.append(gpu)
        require(possible == [int(swapped)], "routing reversal")
        print("Swapped, GPU with certified tile:", swapped, possible)


def regis_tiles(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SUBSET_SHA256:
        raise ValueError("Check REGIS II subset and DAP2 encoding against 实验设计.md")
    data = raw.split(b"Data:\n", 1)[1]
    require(struct.unpack_from(">II", data) == (132 * 129**2,) * 2, "DAP2 shape")
    # Vertical rays through the shared diagonal. Its two hits have equal height
    # and depth, so only the lower local primitive ID can win.
    pixels = [[] for _ in range(128**2)]
    for layer in range(132):
        top = struct.unpack_from(">16641f", data, 8 + 4 * layer * 129**2)
        for i, pixel in enumerate(pixels):
            j = i + i // 128
            corners = top[j], top[j+1], top[j+130], top[j+129]
            if -9999 in corners or not all(map(math.isfinite, corners)):
                continue
            h = struct.unpack(">f", struct.pack(">f", (corners[0] + corners[2]) / 2))[0]
            depth = struct.unpack(">I", struct.pack(">f", 2 - h / 220000))[0]
            key = (depth << 32) | (2 * (layer * 128**2 + i))
            pixel.append(Fragment(key, h, 1 << layer))
    print("REGIS II pixels, valid cells:", len(pixels), sum(map(len, pixels)))
    for y in range(0, 128, 32):
        for x in range(0, 128, 32):
            yield [pixels[row * 128 + col] for row in range(y, y + 32)
                   for col in range(x, x + 32)]


def compare_cards(frame_hits, queries):
    # Two distinct histories per GPU, no overlap across cards. Each four-query
    # subset has three partitions. Only compare ranks, not wall-clock times.
    totals = collections.Counter()
    example = None
    ids = range(len(queries))
    for target, pairs in enumerate(frame_hits):
        for a, b, c, d in itertools.combinations((i for i in ids if i != target), 4):
            for first, second in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
                old_a, new_a = pairs[first]
                old_b, new_b = pairs[second]
                before, after = old_a - old_b, new_a - new_b
                totals["comparisons"] += 1
                if before * after < 0:
                    totals["reversed"] += 1
                    if example is None or abs(after) > example[0]:
                        example = (abs(after), target, first, second, pairs[first], pairs[second])
                if before == 0 and after:
                    totals["tie_broken"] += 1
    require(totals["comparisons"] == 3 * len(queries) * math.comb(len(queries)-1, 4), "pairs")
    print("Two-card equal-tile comparison:", dict(totals))
    if example is not None:
        _, target, first, second, scores_a, scores_b = example
        def show(i):
            return queries[i].limit, ((1 << 132) - 1) ^ queries[i].visible

        print("Largest reversal (height, hidden bits), target and pairs:",
              show(target), list(map(show, first)), list(map(show, second)), scores_a, scores_b)


def check_regis(path):
    layers = (1 << 132) - 1
    hidden = [sum(bits) for n in range(4) for bits in itertools.combinations((1, 2, 16), n)]
    queries = [Query(d, layers ^ mask) for d in (-20, -10, 0, 10, 20) for mask in hidden]
    counts = collections.Counter()
    qids = {q: i for i, q in enumerate(queries)}
    frame_hits = [collections.defaultdict(lambda: [0, 0]) for _ in queries]
    for pixels in regis_tiles(path):
        images = {q: tuple(winner(p, q) for p in pixels) for q in queries}
        # Intern complete tuples by equality, never by a hash alone.
        ids = {tile: i for i, tile in enumerate(images.values())}
        truth = {q: ids[tile] for q, tile in images.items()}
        counts["background_pixels"] += sum(tile.count(BACKGROUND) for tile in images.values())
        # Each nonzero byte marks a pixel lacking the requested winner. Background
        # can always be synthesized. This oracle only checks the index.
        missing = {(a, q): int.from_bytes(bytes(x != y and y != BACKGROUND
                                                for x, y in zip(images[a], images[q])), "little")
                   for a in queries for q in queries}
        built = {}
        for a, b in itertools.combinations(queries, 2):
            pair = tuple(sorted((truth[a], truth[b])))
            if pair not in built:
                built[pair] = checked_index(pixels, images[a], images[b])
            index = built[pair]
            event_count = sum(len(s) for s, _ in index.values())
            counts["endpoints"] += event_count
            counts["payload_bytes"] += len(packed_index(index))
            counts["max_endpoints"] = max(counts["max_endpoints"], event_count)
            counts["max_groups"] = max(counts["max_groups"], len(index))
            counts["groups"] += len(index)
            choices = combinations_of_tiles(images[a], images[b])
            summaries = {k: summarize(tile) for k, tile in choices.items()}
            choice_ids = {k: ids.get(tile) for k, tile in choices.items()}
            for q in queries:
                if q == a or q == b:
                    continue
                counts["total"] += 1
                single = truth[q] in (truth[a], truth[b])
                counts["whole_tile_oracle"] += single
                hit = resolve(index, layers ^ q.visible, q.limit)
                require(hit == (missing[a, q] & missing[b, q] == 0), ("index", a, b, q))
                scores = frame_hits[qids[q]][qids[a], qids[b]]
                scores[0] += single
                scores[1] += hit
                counts["indexed"] += hit
                counts["indexed_extra"] += hit and not single
                mode = select(a, b, q)
                if mode == "scan" or not accepts(summaries[mode], q):
                    counts["fallback_only_oracle"] += single
                    continue
                require(choice_ids[mode] == truth[q], (a, b, q, mode))
                require(hit, ("subset", a, b, q))
                counts["certified"] += 1
                if not single:
                    counts["extra_" + mode] += 1
                    if a.limit == b.limit == q.limit and a.visible | b.visible == q.visible:
                        counts["extra_exact_union"] += 1
    require(counts["total"] == 16 * math.comb(40, 2) * 38, "experiment size")
    print("REGIS II tile checks:", dict(sorted(counts.items())))
    compare_cards(frame_hits, queries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("subset", nargs="?", type=Path)
    args = cli.parse_args()
    check_finite()
    check_breakpoints()
    check_routing()
    if args.subset:
        check_regis(args.subset)
