"""Audit nested splits, fixed-compositor bounds, and a dwell-cost diagnostic on sealed E2 only.

Run with python3 -B. Without --write this makes no file changes. These are
retrospective counts and sensitivity calculations, never deployment forecasts.
"""

import argparse
import itertools
from collections import defaultdict

import numpy as np
import pandas as pd
import reduce_evidence as r

DATA = r.OUTPUT
GROUPS = 1920 * 1080 // 32


def run_bounds(p, width=32, groups=GROUPS):
    """Exact extremes for the number of linear runs given a count, for even group widths."""
    lo = (p + width - 1) // width
    hi = np.minimum(np.minimum(p, (width // 2) * groups), (width + 1) * groups - p)
    return lo, hi


def enumerations():
    # 0 = clipped, 1 = retained but hidden, 2 = eligible. Keys are distinct and in order.
    def query(seq):
        rank = next((i + 1 for i, a in enumerate(seq) if a == 2), len(seq))
        skip = len(seq) if not any(seq) else 0
        return np.array([rank, int(2 in seq), skip, rank - skip])

    nlists = 0
    directions = set()
    for n in range(6):
        for state in itertools.product(range(6), repeat=n):
            seq = tuple(c % 3 for c in state)
            a = tuple(c % 3 for c in state if c < 3)
            b = tuple(c % 3 for c in state if c >= 3)
            q, v, s, h = query(a) + query(b) - query(seq)
            j = q - v
            r.check(
                min(v, j, s) >= 0 and h == v + j - s and v == int(2 in a and 2 in b),
                state,
            )
            directions.add(np.sign(h))
            nlists += 1
    r.check(nlists == 9331 and directions == {-1, 0, 1}, "ordered lists")

    # Exhaust binary groups and compare with the exact formula. Width 32
    # follows by concatenating the all-count constructions in the proof.
    nmasks = 0
    for width, k in [(2, 3), (4, 3), (6, 2), (8, 2)]:
        by_count = defaultdict(set)
        for bits in itertools.product([0, 1], repeat=width * k):
            runs = sum(
                bit and (i % width == 0 or not bits[i - 1])
                for i, bit in enumerate(bits)
            )
            by_count[sum(bits)].add(runs)
            nmasks += 1
        for p, values in by_count.items():
            lo, hi = run_bounds(p, width, k)
            r.check(values == set(range(lo, hi + 1)), ("run extrema", p, width, k))

    # Given remote totals and per-card counts, the true logical saving must
    # lie in the derived bounds for every possible fixed compositor.
    cases = 0
    states = sorted(
        {
            (p, t)
            for p in range(5)
            for t in range(int(run_bounds(p, 4, 1)[0]), int(run_bounds(p, 4, 1)[1]) + 1)
        }
    )
    for n in (2, 4):
        a = np.array(list(itertools.product(states, repeat=n)))
        p, t = a[:, :, 0], a[:, :, 1]
        z = t[:, 1:].sum(axis=1)
        low, high = alternatives(p, z, 4, 1)
        exact = 4 * (p - p[:, :1]) + 8 * (t - t[:, :1])
        r.check(((low <= exact) & (exact <= high)).all(), "root interval")
        by_key = defaultdict(list)
        for i in range(len(p)):
            by_key[tuple(p[i]) + (z[i],)].append(i)
        for ix in by_key.values():
            r.check(np.array_equal(exact[ix].min(axis=0), low[ix[0]]), "attained lower")
            r.check(
                np.array_equal(exact[ix].max(axis=0), high[ix[0]]), "attained upper"
            )
        cases += len(p)
    return nlists, nmasks, cases


def alternatives(p, runs, width=32, groups=GROUPS):
    """Positive W0-Wg favors replacing GPU 0. No card migration costs included."""
    lo, hi = run_bounds(p, width, groups)
    h = hi[:, 1:]
    l = lo[:, 1:]
    lower = np.maximum(l, runs[:, None] - h.sum(axis=1, keepdims=True) + h)
    upper = np.minimum(h, runs[:, None] - l.sum(axis=1, keepdims=True) + l)
    r.check((lower <= upper).all(), "observed remote runs")
    low = np.zeros_like(p)
    high = np.zeros_like(p)
    base = 4 * (p[:, 1:] - p[:, :1])
    low[:, 1:] = base + 8 * (lower - hi[:, :1])
    high[:, 1:] = base + 8 * (upper - lo[:, :1])
    return low, high


def records():
    r.source_lock()
    sources = pd.read_csv(DATA / "sources.csv").set_index("record").sha256
    blocks = r.frame(r.DEV / "design/blocks.csv", keep_default_na=False)
    for k in blocks.loc[blocks.source.eq("E2")].itertuples():
        folder = r.DEV / "E2" / k.block
        idx = folder / "checksums.sha256"
        r.check(sources[idx.relative_to(r.PROJECT).as_posix()] == r.PIN[idx], k.block)
        aud = r.frame(folder / (k.block + ".audit.csv.gz"))
        au = aud.loc[aud.method == "sortedH"]
        fr = r.frame(
            folder / (k.block + ".frames.csv.gz"),
            usecols=[
                "trace",
                "method",
                "round",
                "frame",
                "event",
                "cards",
                "payload",
                "index_bytes",
                "control",
            ],
        )
        # All seven non-V methods must generate identical bytes, including
        # start frames and clears. Check each group across all 24 rounds.
        ids = fr.loc[fr.method.isin(set(r.EIGHT) - {"V"})]
        keys = ["trace", "frame", "cards"]
        same = ids.groupby(keys)
        r.check(
            same.size().eq(7 * 24).all()
            and same[["payload", "index_bytes", "control", "event"]]
            .nunique()
            .eq(1)
            .all()
            .all(),
            "protocol invariance",
        )
        fr = fr[(fr["round"] == 1) & (fr.method == "sortedH")]
        for tr in (k.first, k.second):
            if not tr:
                continue
            detail = {}
            totals = {}
            for n in (1, 2, 4):
                v = au[(au.trace == tr) & (au.cards == n)].sort_values(["frame", "gpu"])
                w = fr[(fr.trace == tr) & (fr.cards == n)].sort_values("frame")
                r.check(
                    len(v) == 180 * n and len(w) == 180 and v["round"].eq(0).all(),
                    (k.block, n, tr),
                )
                r.check(
                    np.array_equal(w.frame, np.arange(180))
                    and np.array_equal(v.frame, np.repeat(np.arange(180), n))
                    and np.array_equal(v.gpu, np.tile(np.arange(n), 180)),
                    tr,
                )
                cols = ["visits", "pruned_length", "live", "changed", "F", "eligible"]
                r.check(v[cols].notna().all().all() and (v.found == v.live).all(), tr)
                detail[n] = {
                    c: v[c].to_numpy(dtype=np.int64).reshape(180, n) for c in cols
                }
                totals[n] = w.reset_index(drop=True)
                r.check(
                    (w.control == 8 * (n - 1)).all()
                    and (w.index_bytes % 8 == 0).all()
                    and np.array_equal(
                        w.payload, 4 * detail[n]["changed"][:, 1:].sum(axis=1)
                    ),
                    tr,
                )
            yield k.model, tr, detail, totals


def observations():
    rows, root = [], []
    for model, trace, a, w in records():
        for n in (1, 2):
            c, f = a[n], a[2 * n]
            inc = {k: f[k].reshape(180, n, 2).sum(axis=2) - v for k, v in c.items()}
            h, s, v = (inc[k] for k in ("visits", "pruned_length", "live"))
            j = h + s - v
            r.check(
                (inc["F"] == 0).all() and (inc["eligible"] == 0).all(), "conservation"
            )
            r.check(
                min(s.min(), v.min(), j.min(), inc["changed"].min()) >= 0,
                (model, trace, n),
            )
            # Every coarse query that already found an eligible sample still
            # finds that exact sample on its child. Check the fine excess.
            r.check(
                (v <= c["live"]).all()
                and (v <= f["live"].reshape(180, n, 2).min(axis=2)).all(),
                trace,
            )
            measure = w[2 * n]
            r.check(measure.event.equals(w[n].event), trace)
            runs = measure.index_bytes.to_numpy(dtype=np.int64) // 8
            p = f["changed"]
            low, high = alternatives(p, runs)
            red = 4 * (p - p[:, :1])
            base = measure.payload + measure.index_bytes + measure.control
            diff_runs = runs - w[n].index_bytes.to_numpy(dtype=np.int64) // 8
            remote = p[:, 1:].sum(axis=1) - c["changed"][:, 1:].sum(axis=1)
            r.check(
                np.array_equal(remote, p[:, 1] + inc["changed"][:, 1:].sum(axis=1)),
                "delta remote",
            )
            before = w[n].payload + w[n].index_bytes + w[n].control
            r.check(
                np.array_equal(4 * remote + 8 * diff_runs + 8 * n, base - before),
                "logical byte change",
            )
            for part, idx in (
                ("all", np.ones(180, dtype=bool)),
                ("edit", measure.event.to_numpy() != "start"),
                ("initial", np.arange(180) == 0),
            ):
                if not idx.any():
                    continue
                q = h[idx].sum(axis=1)
                rows.append(
                    {
                        "model": model,
                        "trace": trace,
                        "coarse": n,
                        "fine": 2 * n,
                        "part": part,
                        "frames": idx.sum(),
                        "extra_hit": v[idx].sum(),
                        "extra_rejected": j[idx].sum(),
                        "extra_bound": s[idx].sum(),
                        "delta_sortedH": q.sum(),
                        "less": (q < 0).sum(),
                        "more": (q > 0).sum(),
                        "remote_delta": remote[idx].sum(),
                        "from_local": p[idx, 1].sum(),
                        "from_remote": inc["changed"][idx, 1:].sum(),
                        "runs_delta": diff_runs[idx].sum(),
                        "byte_delta": (base - before)[idx].sum(),
                        "wire": base[idx].sum(),
                        "fewer_runs": (diff_runs[idx] < 0).sum(),
                        "fewer_bytes": ((base - before)[idx] < 0).sum(),
                        "peak_before": c["visits"][idx].max(axis=1).sum(),
                        "peak_after": f["visits"][idx].max(axis=1).sum(),
                    }
                )
                if part == "initial":
                    r.check(
                        np.array_equal(inc["changed"][idx], v[idx]), "background start"
                    )
                for g in range(2 * n):
                    root.append(
                        {
                            "model": model,
                            "trace": trace,
                            "cards": 2 * n,
                            "part": part,
                            "root": g,
                            "pixels": p[idx, g].sum(),
                            "base": base[idx].sum(),
                            "payload_saving": red[idx, g].sum(),
                            "bytes_min": low[idx, g].sum(),
                            "bytes_max": high[idx, g].sum(),
                        }
                    )
    result = pd.DataFrame(rows)
    check_ref = pd.read_csv(DATA / "E2分区核对.csv")
    both = result[result.part == "all"].merge(
        check_ref, on=["model", "trace", "coarse", "fine"], validate="1:1"
    )
    r.check(
        len(both) == 34
        and (both.extra_hit + both.extra_rejected == both.added_Q).all()
        and (both.extra_bound == both.added_S).all()
        and (both.delta_sortedH == both.delta_QH).all()
        and (both.peak_before == both.peak_sum).all()
        and (both.peak_after == both.fine_peak_sum).all()
        and (both.remote_delta == both.fine_remote_changed - both.remote_changed).all(),
        "earlier audit",
    )
    return result, pd.DataFrame(root)


def dwell():
    obs = pd.read_csv(DATA / "E2_264.csv").set_index(["case", "cards", "method"])
    out = []
    for z, m in itertools.product((1, 4), r.EIGHT):
        one = obs.loc[f"REGIS_s{z}d1", :, m]
        end = obs.loc[f"REGIS_s{z}d180", :, m]
        fifteen = obs.loc[f"REGIS_s{z}d15", :, m]
        for c, f in [(1, 2), (2, 4), (1, 4)]:
            bj, bk = one.loc[c, "B"], one.loc[f, "B"]
            uj, uk = end.loc[c, "U"], end.loc[f, "U"]
            yj, yk = 12 * (bj + 14 * uj), 12 * (bk + 14 * uk)
            delta = uj - uk
            out.append(
                {
                    "zoom": z,
                    "method": m,
                    "coarse": c,
                    "fine": f,
                    "coarse_B": bj,
                    "fine_B": bk,
                    "coarse_U": uj,
                    "fine_U": uk,
                    "crossing": 1 + (bk - bj) / delta if delta else np.nan,
                    "coarse_est": yj,
                    "fine_est": yk,
                    "coarse_actual": fifteen.loc[c, "total"],
                    "fine_actual": fifteen.loc[f, "total"],
                    "predicted_saving": yj - yk,
                    "actual_saving": fifteen.loc[c, "total"] - fifteen.loc[f, "total"],
                    "predicted_order": int(np.sign(yj - yk)),
                    "actual_order": int(
                        np.sign(fifteen.loc[c, "total"] - fifteen.loc[f, "total"])
                    ),
                }
            )
    return pd.DataFrame(out)


def main(write=False):
    tests = enumerations()
    split, roots = observations()
    model = dwell()
    for name, tab in (
        ("split_parts", split),
        ("root_bounds", roots),
        ("endpoint_transfer", model),
    ):
        p = DATA / (name + ".csv")
        buf = tab.to_csv(
            index=False, float_format="%.12g", lineterminator="\n"
        ).encode()
        if write and (not p.exists() or p.read_bytes() != buf):
            p.write_bytes(buf)
        r.check(buf == p.read_bytes(), name)
    print(
        f"checks passed for {tests[0]} ordered lists, {tests[1]} masks and {tests[2]} compositor cases"
    )
    for part in ["all", "edit", "initial"]:
        z = split[split.part == part]
        print(part)
        print(
            z.groupby("coarse")[
                [
                    "extra_hit",
                    "extra_rejected",
                    "extra_bound",
                    "delta_sortedH",
                    "remote_delta",
                    "from_local",
                    "runs_delta",
                    "byte_delta",
                    "fewer_runs",
                    "fewer_bytes",
                ]
            ]
            .sum()
            .to_string()
        )
        g = roots[roots.part == part].groupby(["trace", "model", "cards"])
        print(
            g[["base", "payload_saving", "bytes_min", "bytes_max"]]
            .max()
            .groupby("cards")
            .sum()
            .to_string()
        )
    print(
        model.loc[
            model.method == "sortedH",
            ["zoom", "coarse", "fine", "crossing", "predicted_saving", "actual_saving"],
        ].to_string(index=False)
    )
    print(
        "ordering agreement",
        (model.predicted_order == model.actual_order).sum(),
        "/",
        len(model),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
