"""Verify the paired inputs, check audit counters and recompute all pilot metrics."""

import csv
import gzip
import io
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("REGIS", "DGM", "G0")
SIZES = dict(zip(MODELS, (83_769_368, 34_869_844, 63_621_082)))
PERIOD = 1000 / 60


def check(ok, what):
    if not ok:
        raise ValueError(what)


def quantile(values, q):
    v = sorted(values)
    i = q * (len(v) - 1)
    lo = int(i)
    return v[lo] + (i - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return list(csv.DictReader(f))


def report(folder):
    devices = []
    measurements = defaultdict(list)
    for gpu in range(4):
        rows = read(folder / f"{gpu}.memory.csv")
        check(
            [r["phase"] for r in rows]
            == ["context", "loaded_REGIS", "loaded_DGM", "loaded_G0", "warm"]
            + [f"block_{i}" for i in range(16)],
            "memory samples",
        )
        check(
            all(int(r["gpu"]) == gpu and int(r["mismatched_pixels"]) == 0 for r in rows)
            and int(rows[4]["checked_frames"]) == 1080,
            "pixel check",
        )
        devices.append(
            (int(rows[0]["total_bytes"]), max(int(r["used_bytes"]) for r in rows[4:]))
        )
        frames = read(folder / f"{gpu}.frames.csv.gz")
        check(len(frames) == 16 * 180 * 3, "missing frames")
        for idx, row in enumerate(frames):
            block, within = divmod(idx, 540)
            rep, variant = block // 4, (block + block // 4) % 4
            tick, pos = divmod(within, 3)
            m = (pos + tick // 15 + rep) % 3
            offset = 4 * ((gpu + (m if variant % 2 else 0)) % 4)
            i = (tick + offset) % 180
            label = "spread" if variant % 2 else "aligned"
            method = "sortedH" if variant < 2 else "final"
            check(
                (row["model"], row["method"], row["layout"])
                == (MODELS[m], method, label)
                and tuple(
                    int(row[x])
                    for x in (
                        "gpu",
                        "round",
                        "tick",
                        "input",
                        "offset",
                        "position",
                        "start",
                    )
                )
                == (gpu, rep, tick, i, offset, pos, int(i % 15 == 0)),
                "schedule mismatch",
            )
            begin, end = float(row["begin_ms"]), float(row["end_ms"])
            check(0 <= begin <= end, "invalid response")
            if within:
                earliest = float(frames[idx - 1]["end_ms"]) - (0 if pos else PERIOD)
                check(begin + 0.00001 >= earliest, "overlap on one GPU")
            measurements[method, label, rep].append(row)

    print("Device bytes (reported capacity, highest sample after validation):", devices)
    copies = read(folder / "0.copy.csv")
    check(len(copies) == 21, "copy sample count")
    for model, n in SIZES.items():
        subset = [r for r in copies if r["model"] == model]
        check(
            [int(r["round"]) for r in subset] == list(range(7))
            and all(
                (int(r["cells_bytes"]), int(r["boxes_bytes"]))
                == (20 * n, 28 * ((n + 127) // 128))
                for r in subset
            ),
            "copy input",
        )
        ts = [float(r["copy_ms"]) for r in subset]
        print(model, "copy ms (min, median, max)", min(ts), st.median(ts), max(ts))
    expected = Counter(
        (t, model, phase, (t + phase) % 180)
        for t in range(180)
        for model in MODELS
        for phase in (0, 4, 8, 12)
    )
    out = io.StringIO()
    table = csv.writer(out, lineterminator="\n")
    table.writerow(
        [
            "method",
            "layout",
            "round",
            "frames",
            "max_starts_per_gpu_tick",
            "start_frames",
            "mean_service_ms",
            "p95_response_ms",
            "p99_response_ms",
            "max_response_ms",
            "start_p99_ms",
            "update_p99_ms",
            "late_8",
            "late_period",
            "worst_user_late_8",
            "first_position_p99_wait_ms",
        ]
    )
    for method in ("sortedH", "final"):
        for layout in ("aligned", "spread"):
            parts = [measurements[method, layout, i] for i in range(4)]
            for rep, block in enumerate(parts):
                got = Counter(
                    (int(r["tick"]), r["model"], int(r["offset"]), int(r["input"]))
                    for r in block
                )
                check(expected == got, "the submitted streams differ")
            for rep, rows in [
                *enumerate(parts),
                ("pooled", [r for part in parts for r in part]),
            ]:
                response = [float(r["end_ms"]) for r in rows]
                starts = [r for r in rows if r["start"] == "1"]
                collisions = Counter((r["round"], r["tick"], r["gpu"]) for r in starts)
                check(
                    max(collisions.values()) == (3 if layout == "aligned" else 1),
                    "collisions",
                )
                late = Counter(
                    (r["model"], r["offset"]) for r in rows if float(r["end_ms"]) > 8
                )
                metrics = [
                    st.mean(float(r["end_ms"]) - float(r["begin_ms"]) for r in rows),
                    quantile(response, 0.95),
                    quantile(response, 0.99),
                    max(response),
                    *(
                        quantile(
                            [float(r["end_ms"]) for r in rows if r["start"] == s], 0.99
                        )
                        for s in ("1", "0")
                    ),
                ]
                wake = [float(r["begin_ms"]) for r in rows if r["position"] == "0"]
                table.writerow(
                    [
                        method,
                        layout,
                        rep,
                        len(rows),
                        max(collisions.values()),
                        len(starts),
                        *(f"{v:.6f}" for v in metrics),
                        sum(late.values()),
                        sum(x > PERIOD for x in response),
                        max(late.values(), default=0),
                        f"{quantile(wake, 0.99):.6f}",
                    ]
                )
    return out.getvalue()


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "记录"
    summary = report(folder)
    target = folder / "summary.csv"
    if len(sys.argv) > 1 and not target.exists():
        target.write_text(summary)
    else:
        check(target.read_text() == summary, "summary.csv differs from the raw records")
    print(summary, end="")
