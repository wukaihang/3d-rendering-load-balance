"""Read only selected, completed audit records. No CUDA, timers or held-out trials.

From the repository root, run python3 -B analysis/diagnostics/verify_counts.py
The CSV goes to stdout and diagnostic counts to stderr. Uses the standard library.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import csv
import gzip
import hashlib
import io
import json
import struct
from collections import Counter, defaultdict
from itertools import product

ROOT = R("results/baselines")
CAG = ROOT.parent / "validation"
METHODS = ("list", "listH", "sorted", "sortedH")

# Pin the closed sets cited in the review. File-level verification below reads
# only the records used for the derivations, never the active performance runs.
INDEX_HASHES = {
    ROOT
    / "major/height": "17f2331cf7207ba4e6bedd59555ca87f06f0227cc9f6f3417af92da6f391b204",
    CAG / "checks": "bd185ce888c91887fde9320f0f1a14898c1dff6ae7c1f84b863d0f438d7cf045",
    CAG / "freeze": "10e4fc7833356067afa36f6bd1eca48256c2c30be5d3b46a8d54dedb2f102a02",
    CAG / "E2": "eab7b45e14027c0e54b188950a910f07ad590b02f4386bbb8280c4c51fb1587a",
}


def check(ok, where):
    if not ok:
        raise ValueError(f"Missing, mismatched or inconsistent audit data at {where}")


def check_identities():
    # 3 is the background key. The equality for one stale replica allows ties.
    for a, old, true in product(range(4), repeat=3):
        check(
            (min(a, old) == min(a, true)) == (old == true or a <= min(old, true)),
            (a, old, true),
        )

    # In key order, 0 is clipped, 1 passes the plane but is hidden, 2 is eligible.
    # Count visits by traversing, independently of the algebra in the manuscript.
    def visits(xs, ordered, bounded):
        if bounded and not any(xs):
            return 0
        n = 0
        for state in xs:
            n += 1
            if ordered and state == 2:
                break
        return n

    def evaluate(xs):
        linear = visits(xs, False, False)
        linear_h = visits(xs, False, True)
        q = visits(xs, True, False)
        qh = visits(xs, True, True)
        saved = len(xs) if not any(xs) else 0
        check(linear - linear_h == q - qh == saved, xs)
        return q, saved, qh

    examples = 0
    signs = set()
    for length in range(6):
        for xs in product(range(3), repeat=length):
            q, s, qh = evaluate(xs)
            for assignment in product((0, 1), repeat=length):
                a, b = [
                    evaluate([v for v, j in zip(xs, assignment) if j == i])
                    for i in (0, 1)
                ]
                dq, ds, dh = a[0] + b[0] - q, a[1] + b[1] - s, a[2] + b[2] - qh
                check(dq >= 0 and ds >= 0 and dh == dq - ds, (xs, assignment))
                signs.add((dh > 0) - (dh < 0))
                examples += 1
    check(signs == {-1, 0, 1} and examples == 9331, "partition examples")
    # A parent key changes only if a child key changes. A strict excess may
    # reflect simultaneous changes, including when the parent also changes.
    for a0, b0, a1, b1 in product(range(4), repeat=4):
        parent = int(min(a0, b0) != min(a1, b1))
        children = int(a0 != a1) + int(b0 != b1)
        check(parent <= children, (a0, b0, a1, b1))
    print(
        "discrete cache checks 64, change checks 256, two-way refinements",
        examples,
        file=sys.stderr,
    )


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(p):
    return {
        str(Path(name)): h
        for h, name in (s.split(maxsplit=1) for s in p.read_text().splitlines())
    }


def read(root, name, index):
    buf = (root / name).read_bytes()
    check(hashlib.sha256(buf).hexdigest() == index[name], name)
    if name.endswith(".gz"):
        buf = gzip.decompress(buf)
    return csv.DictReader(io.StringIO(buf.decode()))


def diagnostics(info):
    root = CAG / "checks"
    index = manifest(root / "checksums.sha256")
    check(digest(root / "checksums.sha256") == info["manifests"]["checks"], "checks")

    def rows(name):
        return list(read(root, name + ".csv", index))

    domain = rows("domain")
    check(
        len(domain) == len({r["test"] for r in domain}) == 29
        and all(r["expected_rejection"] == r["rejected"] for r in domain),
        "domain",
    )
    fallback = rows("fallback")
    arms = {"final", "finalC", "top4HC", "listH", "sortedH"}
    check(
        len(fallback) == 40
        and {(r["method"], int(r["frame"])) for r in fallback}
        == {(m, t) for m in arms for t in range(8)},
        "fallback coverage",
    )
    for r in fallback:
        t = int(r["frame"])
        check(
            int(r["fallback"]) == int(t in (2, 3))
            and int(r["moved"]) == int(t != 3)
            and r["local"] == r["global_key"] == r["color"] == "0"
            and r["remote"] == ("NA" if r["cards"] == "1" or t in (2, 3) else "0"),
            r,
        )
    print("domain, fallback", len(domain), len(fallback), file=sys.stderr)
    errors = (
        "local_errors",
        "remote_errors",
        "global_key_errors",
        "color_errors",
        "control_key_errors",
        "control_color_errors",
    )
    for model, traces, length in (
        ("regis", 3, 180),
        ("dgm", 2, 180),
        ("row", 9, 60),
        ("layer", 9, 60),
    ):
        counts = defaultdict(Counter)
        seq = rows(model + ".visibility")
        for r in seq:
            key = model, r["trace"], r["frame"]
            check(all(r[f] == "0" for f in errors), key)
            c = counts[r["trace"]]
            check(int(r["frame"]) == c["frames"], key)
            c["frames"] += 1
            if r["reset"] == "1":
                check(
                    all(
                        r[f] == "0"
                        for f in ("suppressed", "stale", "wrong_keys", "wrong_colors")
                    ),
                    key,
                )
                continue
            check(r["reset"] == "0", key)
            c["updates"] += 1
            c["omitted"] += int(r["suppressed"])
            c["wrong_frames"] += int(int(r["wrong_keys"]) > 0)
            c["wrong_pixel_frames"] += int(r["wrong_keys"])
        check(
            len(counts) == traces
            and all(c["frames"] == length for c in counts.values()),
            model,
        )
        print(model, dict(sum(counts.values(), Counter())), file=sys.stderr)
        if model in ("regis", "dgm"):
            print(model, "slow", dict(counts["slow"]), file=sys.stderr)
        if model == "regis":
            print(
                "rapid 5-9 (frame, suppressed, stale, wrong_keys, wrong_colors)",
                [
                    tuple(
                        int(r[f])
                        for f in (
                            "frame",
                            "suppressed",
                            "stale",
                            "wrong_keys",
                            "wrong_colors",
                        )
                    )
                    for r in seq
                    if r["trace"] == "rapid" and 5 <= int(r["frame"]) <= 9
                ],
                file=sys.stderr,
            )

    total, edges, witness = (
        rows(f) for f in ("endpoint", "endpoint.edges", "endpoint.witness")
    )
    check(len(total) == len(edges) == 32, "8 views x 4 cards")
    ids = ("az", "el", "nz", "gpu", "nonempty")
    check(
        len({tuple(r[f] for f in ids[:-1]) for r in total}) == len(total),
        "duplicate endpoint",
    )
    for a, b in zip(total, edges):
        # The two loggers print the same FP32 normal with different decimal precision.
        check(
            all(a[k] == b[k] for k in ids if k != "nz")
            and struct.pack("<f", float(a["nz"])) == struct.pack("<f", float(b["nz"])),
            "endpoint identities",
        )
        check(int(b["checks"]) == 3 * int(b["nonempty"]) and b["errors"] == "0", b)
    print(
        "nonempty, overestimates, edge checks",
        sum(int(r["nonempty"]) for r in total),
        sum(int(r["wrong_endpoint"]) for r in total),
        sum(int(r["checks"]) for r in edges),
        file=sys.stderr,
    )
    check([int(r["step"]) for r in witness] == [-1, 0, 1], "witness thresholds")
    for r in witness:
        check(
            tuple(
                int(r[f])
                for f in ("az", "el", "gpu", "x", "y", "m_bits", "endpoint_bits")
            )
            == (213, 57, 0, 1577, 364, 0xBD835541, 0xBD83553E),
            "case study",
        )
        background = (1 << 64) - 1
        expected = background if int(r["step"]) == -1 else 4612682506710616675
        check(
            int(r["reference"]) == expected and int(r["endpoint_only"]) == background, r
        )
        check(
            r["reference"] == r["sortedH"]
            and (r["endpoint_only"] != r["reference"]) == (int(r["step"]) >= 0)
            and int(r["d_bits"]) == int(r["m_bits"]) - int(r["step"]),
            r,
        )
        print(
            "witness",
            r["step"],
            hex(int(r["m_bits"])),
            hex(int(r["endpoint_bits"])),
            r["reference"],
            r["endpoint_only"],
            file=sys.stderr,
        )


def legacy():
    root = ROOT / "major/height"
    index = manifest(root / "checksums.sha256")

    def select(label):
        idx = {}
        for r in read(root, "parallel." + label + ".csv", index):
            if r["trace"] == "z4d180":
                key = int(r["frame"]), int(r["gpu"])
                check(key not in idx, key)
                idx[key] = r
        return idx

    q, h = select("queries"), select("bounded")
    trace = [
        r
        for r in csv.reader(io.StringIO((root / "parallel.trace.csv").read_text()))
        if r[0] == "z4d180"
    ]
    check(
        digest(root / "parallel.trace.csv") == index["parallel.trace.csv"]
        and [int(r[2]) for r in trace] == list(range(360))
        and [int(r[2]) for r in trace if r[5] != "edit"] == [0, 180],
        "height view changes",
    )
    check(
        q.keys() == h.keys() == {(t, g) for t in range(360) for g in range(4)},
        "height coverage",
    )
    counts = Counter()
    for (t, g), x in q.items():
        y = h[t, g]
        check(
            all(
                x[f] == y[f]
                for f in (
                    "F",
                    "active",
                    "exhausted",
                    "eligible",
                    "admitted",
                    "max_depth",
                )
            )
            and x["errors"] == y["errors"] == "0",
            (t, g),
        )
        check(int(x["Q"]) - int(y["Q"]) == int(y["saved"]), (t, g))
        if t not in (0, 180):
            counts.update(
                {f: int(y[f]) for f in ("F", "active", "pruned", "exhausted", "saved")}
            )
            counts.update(Q=int(x["Q"]), QH=int(y["Q"]))
    print("height z4d180, 358 updates", dict(counts), file=sys.stderr)


def analyze_block(design, folder, model, traces):
    index = manifest(folder / "checksums.sha256")
    frames = {}
    for r in read(folder, folder.name + ".input.csv.gz", index):
        k = r["trace"], int(r["frame"])
        check(k not in frames and r["model"] == model and r["block"] == folder.name, k)
        frames[k] = r["event"]
    check(set(frames) == {(tr, t) for tr in traces for t in range(180)}, folder)
    for tr in traces:
        check(
            sum(frames[tr, t] == "start" for t in range(180))
            == int(design[model, tr]["views"]),
            tr,
        )
    columns = (
        "F",
        "active",
        "pruned",
        "hidden",
        "found",
        "pruned_length",
        "hidden_length",
        "found_length",
        "inside",
        "eligible",
        "changed",
    )
    stats = {}
    for r in read(folder, folder.name + ".audit.csv.gz", index):
        m = r["method"]
        if m not in METHODS:
            continue
        tr, t, n, g = r["trace"], int(r["frame"]), int(r["cards"]), int(r["gpu"])
        k = tr, t, n, g
        check((tr, t) in frames and n in (1, 2, 4) and 0 <= g < n, k)
        check(
            r["model"] == model
            and r["batch"] == "E2"
            and r["block"] == folder.name
            and r["round"] == "0"
            and frames[tr, t] != "same",
            k,
        )
        check(
            r["local"] == r["global_key"] == r["color"] == "0"
            and r["remote"] == ("0" if g else "NA"),
            k,
        )
        v = tuple(int(r[f]) for f in columns)
        if k not in stats:
            stats[k] = v, {}
        base, visits = stats[k]
        check(
            v == base and m not in visits and min(v) >= 0 and r["found"] == r["live"], k
        )
        visits[m] = int(r["visits"])
    check(len(stats) == len(frames) * 7, folder)
    for k, (v, q) in stats.items():
        check(v[1] == sum(v[2:5]) and v[0] == sum(v[5:8]) and v[0] >= v[8] >= v[9], k)
        if k[1] == 0:
            check(v[10] == v[4], (k, "initial history"))
        check(
            len(q) == 4
            and q["list"] == v[0]
            and q["list"] - q["listH"] == v[5]
            and q["sorted"] - q["sortedH"] == v[5]
            and 0 <= q["sortedH"] <= q["listH"],
            k,
        )
    groups = defaultdict(Counter)
    for (tr, t), event in frames.items():
        for n in (1, 2):
            c = groups[tr, n]
            c["frames"] += 1
            c["starts"] += int(event == "start")
            dq, ds, peak, peak2 = 0, 0, 0, 0
            remote = remote2 = 0
            for g in range(n):
                coarse, q = stats[tr, t, n, g]
                child = [stats[tr, t, 2 * n, 2 * g + j] for j in (0, 1)]
                fine = [sum(v[i] for v, _ in child) for i in range(len(coarse))]
                check(
                    all(fine[i] == coarse[i] for i in (0, 8, 9)),
                    (tr, t, n, g, "conservation"),
                )
                q2 = sum(qc["sorted"] for _, qc in child)
                h2 = sum(qc["sortedH"] for _, qc in child)
                peak = max(peak, q["sortedH"])
                peak2 = max(peak2, *(qc["sortedH"] for _, qc in child))
                delta, gain = q2 - q["sorted"], fine[5] - coarse[5]
                check(
                    delta >= 0 and gain >= 0 and h2 - q["sortedH"] == delta - gain,
                    (tr, t, n, g),
                )
                check(fine[10] >= coarse[10], (tr, t, n, g, "local changes"))
                if g:
                    remote += coarse[10]
                    remote2 += fine[10]
                else:
                    newly_remote = child[1][0][10]
                    remote2 += newly_remote
                c.update(
                    F=coarse[0],
                    Q=q["sorted"],
                    S=coarse[5],
                    QH=q["sortedH"],
                    added_Q=delta,
                    added_S=gain,
                    delta_QH=h2 - q["sortedH"],
                    hidden_length=coarse[6],
                    fine_hidden_length=fine[6],
                    changed=coarse[10],
                    fine_changed=fine[10],
                )
                if event != "start":
                    c.update(edit_changed=coarse[10], fine_edit_changed=fine[10])
                dq += delta
                ds += gain
            c["more" if dq > ds else "less" if dq < ds else "equal"] += 1
            c.update(peak_sum=peak, fine_peak_sum=peak2)
            check(remote2 >= remote + newly_remote, (tr, t, n, "remote changes"))
            c.update(
                remote_changed=remote,
                fine_remote_changed=remote2,
                newly_remote=newly_remote,
            )
            if event != "start":
                c.update(
                    edit_remote=remote,
                    fine_edit_remote=remote2,
                    edit_newly_remote=newly_remote,
                )
            if dq < ds:
                print("decrease", folder.name, model, tr, t, n, dq, ds, file=sys.stderr)
    for (tr, n), c in sorted(groups.items()):
        # A hypothetical, fixed compositor for the whole replay. This only
        # bounds the number of records, excluding runs, synchronization and time.
        local = [
            sum(stats[tr, t, 2 * n, g][0][10] for t in range(180)) for g in range(2 * n)
        ]
        check(
            sum(local) == c["fine_changed"]
            and sum(local[1:]) == c["fine_remote_changed"],
            tr,
        )
        check(local[1] == c["newly_remote"], tr)
        c.update(
            min_remote=sum(local) - max(local), can_reduce=int(max(local) > local[0])
        )
        yield (folder.name, model, tr, n, 2 * n), c


def main():
    check_identities()
    for folder, expected in INDEX_HASHES.items():
        check(digest(folder / "checksums.sha256") == expected, folder)
    info = json.loads((CAG / "freeze/design.json").read_text())
    check(
        digest(CAG / "freeze/design.json")
        == manifest(CAG / "freeze/checksums.sha256")["design.json"],
        "frozen design record",
    )
    diagnostics(info)
    legacy()
    base = CAG / "E2"
    sha = manifest(base / "checksums.sha256")
    check(
        digest(base / "checksums.sha256")
        == json.loads((CAG / "prediction/locked.json").read_text())["inputs"]["E2"]
        and digest(base / "end.utc") == sha["end.utc"],
        "completed E2 index",
    )
    design = CAG / "design"
    check(digest(design / "checksums.sha256") == info["manifests"]["design"], "design")
    index = manifest(design / "checksums.sha256")
    inputs = {
        (r["model"], r["trace"]): r
        for r in read(design, "conditions.csv", index)
        if r["experiment"] == "E2"
    }
    blocks = [r for r in read(design, "blocks.csv", index) if r["source"] == "E2"]
    check(len(inputs) == 17 and len(blocks) == 11, "E2 design")
    found, results = set(), []
    for row in blocks:
        name, model = row["block"], row["model"]
        traces = [t for t in (row["first"], row["second"]) if t]
        for tr in traces:
            check((model, tr) not in found and (model, tr) in inputs, tr)
            found.add((model, tr))
        check(
            digest(base / name / "checksums.sha256") == sha[name + "/checksums.sha256"],
            name,
        )
        results.extend(analyze_block(inputs, base / name, model, traces))
    check(found == set(inputs) and len(results) == 34, "all E2 inputs")
    fields = (
        "frames",
        "starts",
        "F",
        "Q",
        "S",
        "QH",
        "added_Q",
        "added_S",
        "delta_QH",
        "more",
        "equal",
        "less",
        "peak_sum",
        "fine_peak_sum",
        "hidden_length",
        "fine_hidden_length",
        "changed",
        "fine_changed",
        "remote_changed",
        "fine_remote_changed",
        "edit_changed",
        "fine_edit_changed",
        "edit_remote",
        "fine_edit_remote",
        "newly_remote",
        "edit_newly_remote",
        "min_remote",
        "can_reduce",
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("block", "model", "trace", "coarse", "fine") + fields)
    aggregate = defaultdict(Counter)
    for keys, counts in results:
        writer.writerow(keys + tuple(counts[k] for k in fields))
        aggregate[keys[3]].update(counts)
    for n, counts in aggregate.items():
        print(f"E2 {n} to {2 * n}", dict(counts), file=sys.stderr)
    for k in (
        "changed",
        "remote_changed",
        "edit_changed",
        "edit_remote",
        "hidden_length",
        "peak_sum",
    ):
        check(aggregate[1]["fine_" + k] == aggregate[2][k], ("two-card totals", k))


if __name__ == "__main__":
    main()
